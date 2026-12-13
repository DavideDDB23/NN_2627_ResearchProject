"""ResNet-20 per CIFAR. Le 8 head intermedie permettono di uscire prima dell'exit 9.
B è il batch size, C il numero di classi e N il numero totale di immagini."""

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from eesavings.data import to_tensor_batch

# Ogni coppia (channels, size) descrive l'input di una head. Per le feature map quadrate size = height = width.
# Da size ricavo il kernel_size del pooling. Il block 9 usa già il layer finale fc.
HEAD_SHAPES = [(16, 32)] * 3 + [(32, 16)] * 3 + [(64, 8)] * 2
# Il pooling conserva 4 × 4 valori per channel. Con 16, 32 o 64 channels otteniamo 256, 512 o 1024 feature.
FEATURE_DIMS = [channels * 4 * 4 for channels, _ in HEAD_SHAPES]
N_EXITS = len(HEAD_SHAPES) + 1


# He initialization e residual block adattati dalla ResNet per CIFAR.
def _weights_init(module):
    """Inizializza i pesi di Conv2d e Linear tenendo conto di quanti input riceve ogni neurone.
    La varianza 2/fan_in aiuta a mantenere stabile il segnale dopo la ReLU. fan_in conta gli input."""
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.kaiming_normal_(module.weight)


class BasicBlock(nn.Module):
    """Il residual block somma l'output di 2 layer Conv2d 3 × 3 con BatchNorm all'input che passa per lo shortcut.
    Lo shortcut è una identity tranne nei block 4 e 7, dove deve adattare la shape prima della somma."""

    def __init__(self, in_planes, planes, stride=1):
        """Crea il block con in_planes channels in input e planes in output. Con stride 2 dimezza height e width."""
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.stride = stride

    def forward(self, x):
        """Riceve x (B, channels, height, width). Somma l'output del ramo con le 2 Conv2d allo shortcut,
        poi applica la ReLU e restituisce la nuova feature map."""
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.stride == 2:
            # Nei block 4 e 7 uso l'option A senza nuovi parametri. Il subsampling tiene 1 riga e 1 colonna ogni 2.
            # Con lo zero padding aggiungo 8 channels per lato nel block 4 e 16 per lato nel block 7.
            pad = x.shape[1] // 2
            x = F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, pad, pad))
        return F.relu(out + x)


class PooledHead(nn.Module):
    """La head combina max pooling e average pooling sulla feature map del block prima di calcolare i logits.
    Il training determina alpha, il peso del max pooling. L'average pooling pesa 1 − alpha."""

    def __init__(self, channels, size, num_classes):
        """Prepara il pooling e il layer Linear. Da una feature map di lato size ottiene 4 × 4 valori per channel."""
        super().__init__()
        self.alpha = nn.Parameter(torch.rand(1))
        # Con kernel_size 8, 4 o 2 divido le feature map 32 × 32, 16 × 16 o 8 × 8 in 4 × 4 zone.
        self.max_pool = nn.MaxPool2d(size // 4)
        self.avg_pool = nn.AvgPool2d(size // 4)
        self.classifier = nn.Linear(channels * 16, num_classes)
        # Tengo il layer confidence perché compare nel checkpoint e nel conteggio dei MAC.
        self.confidence = nn.Linear(channels * 16, 1)

    def forward(self, x):
        """Riassume x (B, channels, height, width) in feature (B, channels × 16).
        Restituisce i logits (B, C), cioè i valori per classe prima della softmax, e le feature."""
        # alpha può uscire da [0, 1] perché durante il training non gli impongo limiti.
        mixed = self.alpha * self.max_pool(x) + (1 - self.alpha) * self.avg_pool(x)
        features = mixed.flatten(1)
        # Eseguo confidence e ne conto i MAC. Scarto l'output (B, 1), quindi la loss non aggiorna questo layer.
        # Per decidere se uscire uso i logits, da cui ricavo la massima probabilità softmax o lo score cost-aware.
        self.confidence(features)
        return self.classifier(features), features


class MultiExitResNet20(nn.Module):
    """La rete ha 3 stage da 3 residual block. I block 1–8 hanno una head ciascuno, il block 9 usa fc."""

    def __init__(self, num_classes):
        """Costruisce il backbone e aggiunge 8 head. Ogni exit produce num_classes logits per immagine."""
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = nn.ModuleList([BasicBlock(16, 16), BasicBlock(16, 16), BasicBlock(16, 16)])
        self.layer2 = nn.ModuleList([BasicBlock(16, 32, stride=2), BasicBlock(32, 32), BasicBlock(32, 32)])
        self.layer3 = nn.ModuleList([BasicBlock(32, 64, stride=2), BasicBlock(64, 64), BasicBlock(64, 64)])
        self.fc = nn.Linear(64, num_classes)
        # Applico la He initialization al backbone. Le head, create dopo, partono dai pesi iniziali di PyTorch.
        self.apply(_weights_init)

        self.heads = nn.ModuleList([PooledHead(channels, size, num_classes) for channels, size in HEAD_SHAPES])

        self.backbone_frozen = False

    def blocks(self):
        """Elenca i 9 residual block nell'ordine del forward pass."""
        return list(self.layer1) + list(self.layer2) + list(self.layer3)

    def forward(self, x, return_features=False):
        """Calcola i logits (B, 9, C) di tutti gli exit per un batch di immagini (B, 3, 32, 32).
        Con return_features=True restituisce anche le 8 matrici di feature, una per head."""
        # La Conv2d iniziale porta i channels da 3 a 16 e lascia height e width a 32.
        out = F.relu(self.bn1(self.conv1(x)))
        logits, features = [], []
        for index, block in enumerate(self.blocks()):
            out = block(out)
            if index < N_EXITS - 1:
                head_logits, head_features = self.heads[index](out)
                logits.append(head_logits)
                features.append(head_features)
        # All'exit 9 il global average pooling fa la media degli 8 × 8 valori di ogni channel. A fc arrivano 64 feature.
        pooled = F.avg_pool2d(out, out.size(3)).flatten(1)
        logits.append(self.fc(pooled))

        # Raccolgo i logits di tutti gli exit per provare diverse threshold sugli stessi input senza rieseguire la rete.
        logits = torch.stack(logits, dim=1)
        if return_features:
            return logits, features
        return logits

    def backbone_modules(self):
        """Restituisce i layer del backbone, incluso fc. Le 8 head restano fuori."""
        return [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.fc]

    def backbone_parameters(self):
        """Restituisce i pesi e i bias del backbone da allenare nella fase backbone di disjoint e mixed."""
        return [parameter for module in self.backbone_modules() for parameter in module.parameters()]

    def freeze_backbone(self):
        """Tiene il backbone frozen, incluse le statistiche delle BatchNorm, per allenare solo le head."""
        self.backbone_frozen = True
        for parameter in self.backbone_parameters():
            parameter.requires_grad = False
        self.train(self.training)

    def train(self, mode=True):
        """Passa da train a eval o viceversa. Se il backbone è frozen resta in eval anche quando riattivo il train."""
        super().train(mode)
        # Bloccare i pesi non basta. In train le BatchNorm aggiornerebbero ancora media e varianza a ogni batch.
        if self.backbone_frozen:
            for module in self.backbone_modules():
                module.eval()
        return self


def exit_macs(model):
    """Misura i MAC per immagine e restituisce i costi dei 9 residual block, delle 8 head e di fc.
    1 MAC (multiply-accumulate) corrisponde a una moltiplicazione seguita da una somma."""
    # Lavoro su una copia in eval sulla CPU per non spostare il modello originale o cambiarne la modalità.
    model = deepcopy(model).cpu().eval()
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        model(torch.zeros(1, 3, 32, 32))
    # Il contatore di PyTorch conta la moltiplicazione e la somma separatamente. Per ottenere i MAC divido per 2.
    counts = {name: sum(per_operation.values()) // 2 for name, per_operation in counter.get_flop_counts().items()}
    prefix = type(model).__name__

    block_names = [f"layer{stage}.{block}" for stage in (1, 2, 3) for block in range(3)]
    block_macs = [counts[f"{prefix}.{name}"] for name in block_names]
    # Includo la Conv2d iniziale nel costo del block 1 perché la eseguo anche se esco subito.
    block_macs[0] += counts[f"{prefix}.conv1"]
    head_macs = [counts[f"{prefix}.heads.{head}"] for head in range(N_EXITS - 1)]
    fc_macs = counts[f"{prefix}.fc"]

    # Confronto la somma con il totale dello stesso contatore PyTorch per trovare costi mancanti o contati 2 volte.
    assert sum(block_macs) + sum(head_macs) + fc_macs == counts["Global"]
    return block_macs, head_macs, fc_macs


def exit_costs(model):
    """Restituisce i MAC cumulativi fino a ciascuno dei 9 exit e il costo della ResNet-20 plain."""
    block_macs, head_macs, fc_macs = exit_macs(model)
    costs = []
    cost = 0
    for block, classifier in zip(block_macs, head_macs + [fc_macs]):
        cost += block + classifier
        costs.append(cost)
    # La rete plain non ha le 8 head. Se arrivo sempre in fondo spendo più della plain e i savings sono negativi.
    full_cost = sum(block_macs) + fc_macs
    return costs, full_cost


def default_device():
    """Sceglie la GPU NVIDIA, la GPU Apple o la CPU, in ordine di preferenza."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def predict(model, images, dataset, device, batch_size=1000, return_features=False):
    """Elabora le immagini (N, 32, 32, 3) in batch e restituisce 2 output nello stesso ordine degli input.
    L'output 1 contiene i logits (N, 9, C). L'output 2 contiene le feature (N, 4352) se richieste, altrimenti None."""
    model.eval()
    logits, features = [], []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = to_tensor_batch(images[start:start + batch_size], dataset).to(device)
            if return_features:
                batch_logits, batch_features = model(batch, return_features=True)
                # Affianco le feature delle 8 head. Ogni immagine ha 3 × 256 + 3 × 512 + 2 × 1024 = 4352 valori.
                features.append(torch.cat(batch_features, dim=1).cpu())
            else:
                batch_logits = model(batch)
            logits.append(batch_logits.cpu())
    return torch.cat(logits).numpy(), (torch.cat(features).numpy() if return_features else None)
