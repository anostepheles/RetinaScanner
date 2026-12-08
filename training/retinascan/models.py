"""Small, phone-friendly networks plus export wrappers that bake in sigmoid/softmax."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ClsNet(nn.Module):
    def __init__(self, backbone="efficientnet_b0", n_labels=10, n_grades=0, pretrained=True, multilabel=True):
        super().__init__()
        import timm
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        with torch.no_grad():  # some timm models (MobileNetV3) add a conv head after num_features
            self.backbone.eval()
            d = self.backbone(torch.zeros(1, 3, 64, 64)).shape[1]
            self.backbone.train()
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(d, n_labels)
        self.grade_head = nn.Linear(d, n_grades) if n_grades else None
        self.multilabel = multilabel

    def forward(self, x):
        f = self.drop(self.backbone(x))
        out = [self.head(f)]
        if self.grade_head is not None:
            out.append(self.grade_head(f))
        return out


def make_seg(encoder="mobilenet_v2", n_channels=6, pretrained=True):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                    classes=n_channels, decoder_channels=(128, 64, 48, 32, 16))


class ExportCls(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        out = self.net(x)
        first = torch.sigmoid(out[0]) if self.net.multilabel else F.softmax(out[0], 1)
        if len(out) > 1:
            return first, F.softmax(out[1], 1)
        return first


class ExportSeg(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.sigmoid(self.net(x))


# ---------------------------------------------------------------- losses
def masked_bce(logits, y, pos_weight=None):
    """BCE that ignores labels == -1 (dataset didn't annotate that condition)."""
    known = (y >= 0).float()
    loss = F.binary_cross_entropy_with_logits(logits, y.clamp(min=0), pos_weight=pos_weight, reduction="none")
    return (loss * known).sum() / known.sum().clamp(min=1)


def masked_seg_loss(logits, m, avail):
    """BCE + soft Dice, computed only for channels the sample's dataset annotated."""
    a = avail[:, :, None, None]
    bce = F.binary_cross_entropy_with_logits(logits, m, reduction="none")
    bce = (bce * a).sum() / (a.sum() * m.shape[2] * m.shape[3]).clamp(min=1)
    p = torch.sigmoid(logits)
    inter = (p * m).sum((2, 3))
    denom = p.sum((2, 3)) + m.sum((2, 3))
    dice = 1 - (2 * inter + 1) / (denom + 1)
    dice = (dice * avail).sum() / avail.sum().clamp(min=1)
    return bce + dice
