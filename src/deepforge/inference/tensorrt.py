"""TensorRT export (stub). Owner: Adarsh Kumar."""
def export_tensorrt(onnx_path, engine_path, fp16=True):
    try:
        import tensorrt as trt
        builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, trt.Logger(trt.Logger.WARNING))
        parser.parse(open(onnx_path, "rb").read())
        config = builder.create_builder_config(); config.set_flag(trt.BuilderFlag.FP16 if fp16 else trt.BuilderFlag.INT8)
        engine = builder.build_engine(network, config); open(engine_path, "wb").write(engine.serialize())
        return engine_path
    except ImportError:
        print("TensorRT not installed. Install tensorrt to use this."); return None
