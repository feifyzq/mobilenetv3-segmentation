
import torch
import segmentation_models_pytorch as smp
import pytorch_lightning as pl
import onnx
from onnxsim import simplify


class SegModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = smp.Linknet(  #DeepLabV3Plus   Unet    FPN   Linknet
            encoder_name="timm-mobilenetv3_large_100",
            encoder_weights="imagenet",
            in_channels=3,
            classes=34
        )

    def forward(self, x):
        return self.model(x)

def main():

    weights_path = "./weights/Linknet_model_weights_100.pth"

    # get devices
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using {} device.".format(device))

    # create model
    model = SegModel()
    model.to(device)

    # load weights
    state_dict = torch.load(weights_path)
    model_dict = model.state_dict()
    filtered_state_dict = {k: v for k, v in state_dict.items() if k in model_dict}
    model.load_state_dict(filtered_state_dict)
    model.eval()

    export_fp16 = True
    export_onnx_path = './weights/linknet_model_weights_100_fp16.onnx'


    if export_fp16:
        model.half()

    with torch.inference_mode():
        dtype = torch.float16 if export_fp16 else torch.float32
        x = torch.randn(size=(1, 3, 224, 224), dtype=dtype, device=device)
        torch.onnx.export(model=model,
                          args=(x,),
                          f=export_onnx_path,
                          input_names=["input"],
                          output_names=["output"],
                          dynamic_axes={"input": {2: "width", 3: "height"}},
                          opset_version=17)
    # model = onnx.load('./weights/deeplabv3plus_model_weights_100_fp16.onnx')
    # simplified_model, check = simplify(model)
    # onnx.save(simplified_model, './weights/deeplabv3plus_model_weights_100_fp16_sim.onnx')

if __name__ == '__main__':
    main()


