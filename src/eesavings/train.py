"""Training delle ResNet-20 multi-exit. B è il batch size e C il numero di classi."""

import os

import torch
import torch.nn.functional as F

from eesavings.models import N_EXITS

PHASES = ["backbone", "all", "all_sd", "heads"]

LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4

# Nella self-distillation ogni head imita anche l'exit 9. alpha è il peso della distillation loss (KL).
# tau è la temperature della softmax. Se la aumento, le probabilità delle classi si avvicinano tra loro.
SD_ALPHA = 0.5
SD_TAU = 3.0


def joint_loss(logits, labels):
    """Confronta i logits di ogni exit con le label vere (B,) usando la cross-entropy e restituisce la media.
    Ogni exit ha lo stesso peso, sia con i 9 exit (B, 9, C) sia con le sole 8 head (B, 8, C)."""
    return torch.stack([F.cross_entropy(logits[:, exit_index], labels) for exit_index in range(logits.shape[1])]).mean()


def self_distillation_loss(logits, labels, alpha=SD_ALPHA, tau=SD_TAU):
    """Calcola la loss media di joint_sd dai logits (B, 9, C) e dalle label (B,).
    Ogni head impara dalle label e dalle probabilità dell'exit 9, che qui fa da teacher."""
    # Con detach blocco il gradiente della KL verso il teacher. La KL può comunque aggiornare il backbone
    # passando dalle head. Con tau > 1 anche le classi meno probabili hanno più peso nel confronto.
    teacher = F.softmax(logits[:, -1].detach() / tau, dim=1)
    losses = []
    for exit_index in range(logits.shape[1] - 1):
        cross_entropy = F.cross_entropy(logits[:, exit_index], labels)
        # La KL divergence misura quanto le probabilità della head si discostano da quelle del teacher.
        # Per KL(teacher, head) passo a PyTorch i log delle probabilità della head e le probabilità del teacher.
        distillation = F.kl_div(F.log_softmax(logits[:, exit_index] / tau, dim=1), teacher, reduction="batchmean")
        # Con tau più alta i gradienti della KL si riducono. Moltiplico per tau^2 per compensare questo effetto.
        losses.append((1 - alpha) * cross_entropy + alpha * tau ** 2 * distillation)
    # L'exit 9 impara solo dalle label vere. Nella media finale pesa quanto ciascuna head.
    losses.append(F.cross_entropy(logits[:, -1], labels))
    return torch.stack(losses).mean()


def phase_loss(phase, logits, labels):
    """Sceglie quali exit contribuiscono alla loss del batch, dati la fase, i logits (B, 9, C) e le label (B,).
    Restituisce 1 valore da usare per aggiornare i pesi."""
    if phase == "backbone":
        # disjoint e mixed iniziano con la sola cross-entropy dell'exit 9 per allenare il backbone.
        return F.cross_entropy(logits[:, -1], labels)
    if phase == "all":
        # joint e la fase 2 di mixed usano la cross-entropy su tutti i 9 exit.
        return joint_loss(logits, labels)
    if phase == "all_sd":
        return self_distillation_loss(logits, labels)
    if phase == "heads":
        # Nella fase 2 di disjoint il backbone è frozen. Alleno solo le 8 head.
        return joint_loss(logits[:, :-1], labels)
    raise ValueError(phase)


@torch.no_grad()
def accuracy_per_exit(model, loader, device):
    """Restituisce la validation accuracy di ciascuno dei 9 exit, cioè la frazione di immagini classificate bene."""
    model.eval()
    correct = torch.zeros(N_EXITS, dtype=torch.long, device=device)
    total = 0
    for images, labels in loader:
        # Per ogni exit scelgo la classe con il logit più alto. Dai logits (B, 9, C) ottengo le classi scelte (B, 9).
        predictions = model(images.to(device)).argmax(dim=2)
        # Con (B, 1) confronto la stessa label con tutti i 9 exit. Sommo sul batch e ottengo 9 conteggi.
        correct += (predictions == labels.to(device)[:, None]).sum(dim=0)
        total += len(labels)
    return (correct.float() / total).tolist()


def train_phase(model, phase, train_loader, val_loader, epochs, device, seed):
    """Allena il modello nella fase scelta e ne aggiorna i pesi direttamente.
    A ogni epoch stampa la training loss e la validation accuracy degli exit 1 e 9."""
    # Ogni fase ha il suo seed. Lo imposto anche nel DataLoader per riprodurre l'ordine dei batch
    # e i seed dei worker anche se carico il backbone dal checkpoint invece di riaddestrarlo.
    phase_seed = 1000 * seed + PHASES.index(phase)
    torch.manual_seed(phase_seed)
    train_loader.generator.manual_seed(phase_seed)
    if phase == "heads":
        model.freeze_backbone()
        parameters = model.heads.parameters()
    elif phase == "backbone":
        parameters = model.backbone_parameters()
    else:
        parameters = model.parameters()
    optimizer = torch.optim.SGD(parameters, lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    # gamma moltiplica il learning rate a ogni milestone. Qui lo divido per 10 al 50% e al 75% della fase.
    milestones = [max(1, epochs // 2), max(1, (3 * epochs) // 4)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    for epoch in range(1, epochs + 1):
        # La validation ha messo la rete in eval. Riattivo il train per i layer da allenare, incluse le loro BatchNorm.
        model.train()
        total_loss, n_seen = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = phase_loss(phase, logits, labels)
            # PyTorch somma i gradienti di più chiamate a backward. Li azzero per usare solo quelli del batch corrente.
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # L'ultimo batch può essere più piccolo. Peso la loss per il numero di immagini del batch.
            total_loss += loss.item() * len(labels)
            n_seen += len(labels)
        scheduler.step()
        val_accuracy = accuracy_per_exit(model, val_loader, device)
        print(f"{phase} epoch {epoch}/{epochs} loss {total_loss / n_seen:.3f} "
              f"val acc exit 1 {val_accuracy[0]:.3f} exit 9 {val_accuracy[-1]:.3f}", flush=True)


def save_model(model, path):
    """Salva lo state_dict in path. Sostituisce il checkpoint solo quando ha finito di scrivere il file."""
    temporary_path = path + ".tmp"
    torch.save(model.state_dict(), temporary_path)
    os.replace(temporary_path, path)


def load_model(model, path):
    """Carica il checkpoint da path passando per la CPU. Restituisce il modello con i pesi aggiornati."""
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def train_backbone(make_model, train_loader, val_loader, epochs, device, backbone_dir, seed):
    """Allena e salva il backbone che disjoint e mixed condividono a parità di seed. Se il file esiste, lo riusa."""
    backbone_path = os.path.join(backbone_dir, "model.pt")
    if os.path.exists(backbone_path):
        return
    os.makedirs(backbone_dir, exist_ok=True)
    model = make_model().to(device)
    train_phase(model, "backbone", train_loader, val_loader, epochs, device, seed)
    save_model(model, backbone_path)


def train_regime(make_model, regime, train_loader, val_loader, epochs, device, run_dir, backbone_dir, seed):
    """Allena la rete con il regime scelto e ne salva i pesi in run_dir.
    Ogni regime dura 2 × epochs in totale, inclusa l'eventuale fase già salvata nel checkpoint."""
    os.makedirs(run_dir, exist_ok=True)

    # joint e joint_sd allenano i 9 exit in 1 fase.
    if regime in ("joint", "joint_sd"):
        model = make_model().to(device)
        phase = "all" if regime == "joint" else "all_sd"
        train_phase(model, phase, train_loader, val_loader, 2 * epochs, device, seed)
    else:
        # disjoint e mixed partono dagli stessi pesi. Solo mixed riaddestra anche il backbone.
        train_backbone(make_model, train_loader, val_loader, epochs, device, backbone_dir, seed=seed)
        model = load_model(make_model(), os.path.join(backbone_dir, "model.pt")).to(device)
        phase = "heads" if regime == "disjoint" else "all"
        train_phase(model, phase, train_loader, val_loader, epochs, device, seed)

    save_model(model, os.path.join(run_dir, "model.pt"))
