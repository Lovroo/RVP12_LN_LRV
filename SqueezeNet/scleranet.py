from torch import nn


class ScleraNET(nn.Module):
    def __init__(self, n_classes, gaze=True):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(3, 128, 7, stride=2, padding='valid'),
            nn.MaxPool2d(kernel_size=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding='same'),
            nn.Conv2d(128, 128, 3, padding='same'),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding='same'),
            nn.Conv2d(256, 256, 3, padding='same'),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding='same'),
            nn.Conv2d(512, 512, 3, padding='same'),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),  # GAP
        )

        if not n_classes:
            self.head = nn.Identity()
            return
        self.head = nn.Sequential(
            nn.Linear(512, 512),
            nn.Dropout(.5),
            nn.Linear(512, n_classes),
        )
        if gaze:
            self.gaze_head = nn.Sequential(
                nn.Linear(512, 512),
                nn.Linear(512, 4),
            )

        def init_weights(m):
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(.01)
        self.apply(init_weights)


    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = x.view(x.size(0), -1)
        out = self.head(x)
        if not hasattr(self, 'gaze_head'):
            return out
        gaze_out = self.gaze_head(x)
        return out, gaze_out

def build_model(n_classes, image_size=None, gaze=False, **kw):
    return ScleraNET(n_classes, gaze=gaze)

MODEL = ScleraNET