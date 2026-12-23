"""The models of the tests and the layers whose states are kept."""
MODELS = {"smol135": ("HuggingFaceTB/SmolLM2-135M", [5, 10, 15, 20, 25]), "qwen25": ("Qwen/Qwen2.5-0.5B", [4, 8, 12, 16, 20]), "smol3": ("HuggingFaceTB/SmolLM3-3B", [6, 12, 18, 24, 30])}
def path(m): return MODELS[m][0]
def layers(m): return MODELS[m][1]
