
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QWidget, QFileDialog, QComboBox, QLineEdit
from PyQt5.QtGui import QPixmap

from predict import predict_res

class ImageSegmentationUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("图像分割系统")
        self.setGeometry(100, 100, 1100, 600)

        self.original_image_label = QLabel("原始图片")
        self.original_image = QLabel()
        self.result_image_label = QLabel("分割结果")
        self.result_image = QLabel()

        self.browse_button = QPushButton("选择图片")
        self.browse_button.clicked.connect(self.browse_image)
        self.segment_button = QPushButton("开始分割")
        self.segment_button.clicked.connect(self.segment_image)

        self.model_label = QLabel("选择模型")  # 文字标签：选择模型
        self.model_combo = QComboBox()  # 下拉式选择模型
        self.model_combo.addItem("DeepLabV3Plus")  # 添加模型选项
        self.model_combo.addItem("UNet")
        self.model_combo.addItem("Linknet")
        self.model_combo.addItem("FPN")

        self.fps_label = QLabel("帧率")  # 文字标签：帧率
        self.fps_textbox = QLineEdit()  # 文本框：显示fps值
        self.fps_textbox.setReadOnly(True)  # 设置为只读

        fps_layout = QHBoxLayout()  # 创建水平布局
        fps_layout.addWidget(self.fps_label)  # 添加帧率标签
        fps_layout.addWidget(self.fps_textbox)  # 添加帧率文本框

        model_layout = QHBoxLayout()  # 创建水平布局
        model_layout.addWidget(self.model_label)  # 添加选择模型标签
        model_layout.addWidget(self.model_combo)  # 添加选择模型部件

        labels_layout = QHBoxLayout()
        labels_layout.addWidget(self.original_image_label)
        labels_layout.addWidget(self.result_image_label)

        image_layout = QHBoxLayout()
        image_layout.addWidget(self.original_image)
        image_layout.addWidget(self.result_image)

        buttons_layout = QHBoxLayout()
        buttons_layout.addWidget(self.browse_button)
        buttons_layout.addWidget(self.segment_button)

        model_selection_layout = QVBoxLayout()
        model_selection_layout.addLayout(labels_layout)
        model_selection_layout.addLayout(image_layout)
        model_selection_layout.addLayout(model_layout)
        model_selection_layout.addLayout(buttons_layout)
        model_selection_layout.addLayout(fps_layout)

        widget = QWidget()
        widget.setLayout(model_selection_layout)
        self.setCentralWidget(widget)

        self.blank_image_path = "./white.jpg"
        blank_pixmap = QPixmap(self.blank_image_path)
        self.original_image.setPixmap(blank_pixmap.scaled(512, 512))
        self.result_image.setPixmap(blank_pixmap.scaled(512, 512))

    def segment_image(self):
        image_path = getattr(self, 'image_path', None)
        if image_path is None:
            return

        selected_model = self.model_combo.currentText()  # 获取选择的模型
        if selected_model == "Linknet":
            weights_path = "./weights/Linknet_model_weights_100.pth"
            output_path = './predicted_mask_Linknet.png'
        elif selected_model == "UNet":
            weights_path = "./weights/unet_model_weights_100.pth"
            output_path = './predicted_mask_unet.png'
        elif selected_model == "DeepLabV3Plus":
            weights_path = "./weights/deeplabv3plus_model_weights_100.pth"
            output_path = './predicted_mask_deeplabv3plus.png'
        elif selected_model == "FPN":
            weights_path = "./weights/fpn_model_weights_100.pth"
            output_path = './predicted_mask_fpn.png'
        else:
            weights_path = ""
            output_path = ""

        fps = predict_res(image_path, output_path, weights_path, selected_model)

        pixmap = QPixmap(output_path)
        self.result_image.setPixmap(pixmap.scaled(512, 512))

        self.fps_textbox.setText(str(fps))

    def browse_image(self):
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(self, "选择图片", "", "Image Files (*.png *.jpg *.jpeg)")
        if file_path:
            self.image_path = file_path
            pixmap = QPixmap(file_path)
            self.original_image.setPixmap(pixmap.scaled(512, 512))
        else:
            # No image selected, update result_image to the blank image
            blank_pixmap = QPixmap(self.blank_image_path)
            self.original_image.setPixmap(blank_pixmap.scaled(512, 512))
            self.result_image.setPixmap(blank_pixmap.scaled(512, 512))

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = ImageSegmentationUI()
    window.show()
    sys.exit(app.exec_())