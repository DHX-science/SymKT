from contextvars import ContextVar

NAMES = ("eegnet","eegconformer","eegnex","eegtcnet","atcnet","msvtnet")
selected = ContextVar("backbone", default="eegnet")


eegnet_dropout = ContextVar("eegnet_dropout", default=0.5)


def class_count(state):
    if selected.get() != "eegnet":
        return 4  # Registered exclusively for the four-class BCI IV 2a task.
    return len(state["final_layer.conv_classifier.bias"])


def paper_model(channels, samples, rate, classes):
    from .paper_backbones import ModernBackboneModel
    return ModernBackboneModel(selected.get(),channels,samples,rate,classes)
