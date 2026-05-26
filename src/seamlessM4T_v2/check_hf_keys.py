from transformers import SeamlessM4Tv2Model, SeamlessM4Tv2Config
config = SeamlessM4Tv2Config()
model = SeamlessM4Tv2Model(config)
print("HF Model keys:", list(model.state_dict().keys())[:10])
