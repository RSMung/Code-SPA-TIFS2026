from pytorch_lightning.loggers import TensorBoardLogger
from pathlib import Path
from SaMam.TRAIN.lightning_module import dataset
# import io
# import sys

# class TensorBoardImageLogger(TensorBoardLogger):
#     """
#     Wrapper for TensorBoardLogger which logs images to disk,
#         instead of the TensorBoard log file.
#     """

#     def __init__(self, *args, **kwargs):
#         super().__init__(*args, **kwargs)
#         exp = self.experiment

#         # if not hasattr(exp, 'add_image'):
#         exp.add_image = self.add_image

#     def add_image(self, tag, img_tensor, global_step):
#         dir = Path(self.log_dir, 'images')
#         dir.mkdir(parents=True, exist_ok=True)

#         file = dir.joinpath(f'{tag}_{global_step:09}.jpg')
#         dataset.save(img_tensor, file)


# class StdoutToTensorBoard(io.StringIO):
#     """
#     用于将 print 输出重定向到 TensorBoard 中。
#     """
#     def __init__(self, logger):
#         super().__init__()
#         self.logger = logger

#     def write(self, text):
#         super().write(text)
#         if text.strip():  # 仅在文本非空时记录
#             self.logger.experiment.add_text('stdout', text, self.logger._step)
#         sys.stdout.flush()


class TensorBoardImageLogger(TensorBoardLogger):
    """
    Singleton wrapper for TensorBoardLogger which logs images to disk,
    instead of the TensorBoard log file.
    """
    _instance = None

    def __init__(self, *args, **kwargs):
        # 防止外部直接初始化多个实例
        if TensorBoardImageLogger._instance is not None:
            raise RuntimeError("Use TensorBoardImageLogger.instance() to get the singleton instance.")
        
        super().__init__(*args, **kwargs)
        exp = self.experiment
        exp.add_image = self.add_image  # monkey patch: 替换 add_image
        self._step = 0  # 可选：跟踪当前 step

        # 保存当前实例
        TensorBoardImageLogger._instance = self

        # 重定向 stdout 到 TensorBoard
        # sys.stdout = StdoutToTensorBoard(self)

    @classmethod
    def instance(cls, *args, **kwargs):
        if cls._instance is None:
            cls(*args, **kwargs)
        return cls._instance

    def add_image(self, tag, img_tensor, global_step=None):
        global_step = self._step if global_step is None else global_step
        dir = Path(self.log_dir, 'images')
        dir.mkdir(parents=True, exist_ok=True)
        file = dir.joinpath(f'{tag}_{global_step:09}.jpg')
        dataset.save(img_tensor, file)

    def add_text(self, tag, text, global_step=None):
        global_step = self._step if global_step is None else global_step
        self.experiment.add_text(tag, str(text), global_step)

    def set_step(self, step):
        self._step = step
