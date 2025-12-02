from mmengine.config import read_base

# TODO: Import your custom model class
# from your_model_module import YourModelClass

with read_base():
    from opencompass.configs.datasets.hellaswag.hellaswag_gen_6faab5 import hellaswag_datasets

models = [
    dict(
        type=None,  # TODO: Replace with your model class
        path='',  # TODO: Specify your model path
        max_out_len=100,
        max_seq_len=2048,
        batch_size=1,
    )
]

for dataset in hellaswag_datasets:
    dataset['abbr'] = 'hellaswag'

datasets = hellaswag_datasets