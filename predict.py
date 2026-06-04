import time
import torch
from PIL import Image

import segmentation_models_pytorch as smp
import pytorch_lightning as pl
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

from torchvision import transforms  #放最后



class SegModel(pl.LightningModule):
    def __init__(self, model_arch, encoder_weights, in_channels, num_classes):
        super().__init__()
        self.model = model_arch(
            encoder_name=encoder_weights,
            encoder_weights="imagenet",
            in_channels=in_channels,
            classes=num_classes
        )

    def forward(self, x):
        return self.model(x)

def time_synchronized():
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    return time.time()

def predict_res(img_path,output_path,weights_path,modelxz):

    # get devices
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using {} device.".format(device))

    # create model
    if modelxz == "Linknet":
        model_architecture = smp.Linknet
    elif modelxz == "UNet":
        model_architecture = smp.Unet
    elif modelxz == "DeepLabV3Plus":
        model_architecture = smp.DeepLabV3Plus
    elif modelxz == "FPN":
        model_architecture = smp.FPN

    encoder_weights = "timm-mobilenetv3_large_100"
    in_channels = 3
    num_classes = 34

    model = SegModel(model_architecture, encoder_weights, in_channels, num_classes)
    model.to(device)

    # load weights
    state_dict = torch.load(weights_path)
    model_dict = model.state_dict()
    filtered_state_dict = {k: v for k, v in state_dict.items() if k in model_dict}
    model.load_state_dict(filtered_state_dict)
    model.eval()

    # load test image
    image = Image.open(img_path)
    image_tensor = transforms.ToTensor()(image).unsqueeze(0).to(device)

    # perform inference
    with torch.no_grad():
        start_time = time_synchronized()
        output = model(image_tensor)
        end_time = time_synchronized()

    # post-process output
    predicted_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()


    print("Inference time: {:.2f} ms".format((end_time - start_time) * 1000))
    fps=1/(end_time - start_time)
    fps = round(fps, 2)  # 保留两位小数

    # visualize and save predicted mask

    plt.imshow(predicted_mask)
    plt.axis('off')
    fig = plt.gcf()
    fig.set_size_inches(512/100,512/100)
    plt.gca().xaxis.set_major_locator(plt.NullLocator())
    plt.gca().yaxis.set_major_locator(plt.NullLocator())
    plt.subplots_adjust(top = 1, bottom = 0, right = 1, left = 0, hspace = 0, wspace = 0)
    plt.margins(0,0)
    fig.savefig(output_path, format='png', transparent=False, dpi=100, pad_inches = 0)
    #plt.show()
    return fps


def main():
    img_path='./img1.png'
    output_path='./deep_res1.png'
    weights_path = "./weights/deeplabv3plus_model_weights_100.pth"
    modelxz="DeepLabV3Plus"  #UNet   Linknet  DeepLabV3Plus  FPN
    pre_fps=predict_res(img_path,output_path,weights_path,modelxz)
    print(pre_fps)


if __name__ == '__main__':
    main()


