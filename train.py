import warnings
warnings.filterwarnings("ignore")
from ultralytics import YOLO

# Load a model
model = YOLO("./ultralytics/cfg/models/11/yolo11-LMSPConv-C3k2_PKI-SlimNeck.yaml")  # build a new model from YAML
# model = YOLO("./runs/my-pvel/train-LMSPConv/weights/last.pt")
# model = YOLO("yolo11n.pt")  # load a pretrained model (recommended for training)
# model = YOLO("yolo11n.yaml").load("yolo11n.pt")  # build from YAML and transfer weights

# Train the model
if __name__ == '__main__':
    results = model.train(data="D:\Dataset\my-pvel\data.yaml",
                          epochs=300,
                          device='0',
                          patience=0,
                          optimizer='SGD',
                          momentum=0.9,
                          imgsz=640,
                          project='./runs/exp-pvel',
                          name='train-LMSPConv-C3k2_PKI-SlimNeck',
                          resume=True,
                          )

