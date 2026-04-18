import sys
from PySide2.QtWidgets import QApplication, QMainWindow, QPushButton, QVBoxLayout, QWidget, QTextEdit, QFileDialog, \
    QLabel, QLineEdit
from PySide2.QtCore import Qt
from PySide2.QtGui import QFont

# 导入你现有的模块
from modelling.model import build_model
from dataset.Dataloader import build_dataloader
from utils.misc import load_config, get_logger, make_writer, move_to_device
from utils.metrics import bleu, rouge, wer_list
from utils.optimizer import build_optimizer, build_scheduler
from utils.progressbar import ProgressBar
from prediction import evaluation  # 假设你的 evaluation 函数在这个文件中


class HandSignRecognitionGUI(QMainWindow):
    def __init__(self):
        super().__init__()

        self.initUI()
        self.cfg = None
        self.model = None
        self.val_dataloader = None
        self.logger = None
        self.tb_writer = None

    def initUI(self):
        # 设置窗口标题和大小
        self.setWindowTitle('手语识别与翻译')
        self.setGeometry(100, 100, 800, 600)

        # 创建主布局
        layout = QVBoxLayout()

        # 创建控件
        self.config_path_label = QLabel('配置文件路径:')
        self.config_path_edit = QLineEdit()
        self.load_config_button = QPushButton('加载配置文件')
        self.load_config_button.clicked.connect(self.load_config)

        self.model_path_label = QLabel('模型路径:')
        self.model_path_edit = QLineEdit()
        self.load_model_button = QPushButton('加载模型')
        self.load_model_button.clicked.connect(self.load_model)

        self.start_evaluation_button = QPushButton('开始评估')
        self.start_evaluation_button.clicked.connect(self.start_evaluation)
        self.start_evaluation_button.setEnabled(False)  # 初始禁用

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont('Courier New', 10))

        # 将控件添加到布局中
        layout.addWidget(self.config_path_label)
        layout.addWidget(self.config_path_edit)
        layout.addWidget(self.load_config_button)
        layout.addWidget(self.model_path_label)
        layout.addWidget(self.model_path_edit)
        layout.addWidget(self.load_model_button)
        layout.addWidget(self.start_evaluation_button)
        layout.addWidget(self.log_text)

        # 创建中心部件并设置布局
        central_widget = QWidget()
        central_widget.setLayout(layout)
        self.setCentralWidget(central_widget)

    def log(self, message):
        self.log_text.append(message)

    def load_config(self):
        config_path, _ = QFileDialog.getOpenFileName(self, '选择配置文件', '', 'Config Files (*.yaml *.yml)')
        if config_path:
            self.config_path_edit.setText(config_path)
            self.log(f'配置文件路径: {config_path}')
            self.cfg = load_config(config_path)
            self.logger = get_logger()
            self.tb_writer = make_writer(self.cfg['training']['model_dir'])
            self.log('配置文件加载成功')

    def load_model(self):
        model_path, _ = QFileDialog.getOpenFileName(self, '选择模型文件', '', 'Model Files (*.pth *.pt)')
        if model_path:
            self.model_path_edit.setText(model_path)
            self.log(f'模型路径: {model_path}')
            self.model = build_model(self.cfg)
            state_dict = torch.load(model_path, map_location='cuda')
            neq_load_customized(self.model, state_dict['model_state'], verbose=True)
            self.log('模型加载成功')
            self.start_evaluation_button.setEnabled(True)  # 启用开始评估按钮

    def start_evaluation(self):
        if not self.cfg or not self.model:
            self.log('请先加载配置文件和模型！')
            return

        self.log('开始评估...')
        do_translation = self.cfg['task'] != 'S2G'
        do_recognition = self.cfg['task'] != 'G2T'

        for split in ['dev', 'test']:
            self.log(f'Evaluate on {split} set')
            dataloader, sampler = build_dataloader(self.cfg, split, self.model.text_tokenizer,
                                                   self.model.gloss_tokenizer)
            self.val_dataloader = dataloader
            evaluation_results = evaluation(
                model=self.model,
                val_dataloader=self.val_dataloader,
                cfg=self.cfg,
                tb_writer=self.tb_writer,
                epoch=state_dict.get('epoch', 0),
                global_step=state_dict.get('global_step', 0),
                generate_cfg=self.cfg['testing']['cfg'],
                save_dir=os.path.join(self.cfg['training']['model_dir'], 'prediction', split),
                do_translation=do_translation,
                do_recognition=do_recognition
            )
            self.log(f'Evaluation results for {split} set: {evaluation_results}')


if __name__ == '__main__':
    app = QApplication(sys.argv)
    gui = HandSignRecognitionGUI()
    gui.show()
    sys.exit(app.exec_())