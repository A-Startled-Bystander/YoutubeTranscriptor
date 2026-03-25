import importlib.util


def isHuggingFaceHub():
    spec = importlib.util.find_spec("huggingface_hub")
    if spec is None:
        print("huggingface_hub not installed. Please install it with:")
        print("pip install huggingface_hub")
        return False
    else:
        print("huggingface_hub is installed!")
        return True