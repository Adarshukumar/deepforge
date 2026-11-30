"""Export to ONNX. Owner: Adarsh Kumar."""
import argparse
from deepforge.models.cnn import resnet50
from deepforge.inference import export_onnx
def main():
    p = argparse.ArgumentParser(); p.add_argument("--output", default="model.onnx"); args = p.parse_args()
    print("Exported:", export_onnx(resnet50(10), args.output))
if __name__ == "__main__": main()
