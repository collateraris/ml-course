import numpy as np


class Module:
    def __init__(self):
        self.output = self.gradInput = None
        self.training = True

    def forward(self, input):
        return self.updateOutput(input)

    def backward(self, input, gradOutput):
        self.updateGradInput(input, gradOutput)
        self.accGradParameters(input, gradOutput)
        return self.gradInput

    def updateOutput(self, input):
        raise NotImplementedError

    def updateGradInput(self, input, gradOutput):
        raise NotImplementedError

    def accGradParameters(self, input, gradOutput):
        pass  # Слои без обучаемых весов.

    def zeroGradParameters(self):
        for grad in self.getGradParameters():
            grad.fill(0)

    def getParameters(self):
        return []

    def getGradParameters(self):
        return []

    def train(self):
        self.training = True

    def evaluate(self):
        self.training = False

    def __repr__(self):
        return type(self).__name__


class Sequential(Module):
    def __init__(self):
        super().__init__()
        self.modules = []

    def add(self, module):
        if not self.training:
            module.evaluate()
        self.modules.append(module)

    def updateOutput(self, input):
        x = input
        for module in self.modules:
            x = module.forward(x)
        self.output = x
        return self.output

    def backward(self, input, gradOutput):
        grad = gradOutput
        for i in reversed(range(len(self.modules))):
            layer_input = input if i == 0 else self.modules[i - 1].output
            grad = self.modules[i].backward(layer_input, grad)
        self.gradInput = grad
        return self.gradInput

    def zeroGradParameters(self):
        for module in self.modules:
            module.zeroGradParameters()

    def getParameters(self):
        return [module.getParameters() for module in self.modules]

    def getGradParameters(self):
        return [module.getGradParameters() for module in self.modules]

    def train(self):
        super().train()
        for module in self.modules:
            module.train()

    def evaluate(self):
        super().evaluate()
        for module in self.modules:
            module.evaluate()

    def __getitem__(self, index):
        return self.modules[index]

    def __repr__(self):
        return "\n".join(map(str, self.modules))


class Linear(Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        scale = 1 / np.sqrt(n_in)
        self.W = np.random.uniform(-scale, scale, (n_out, n_in)).astype(np.float32)
        self.b = np.random.uniform(-scale, scale, n_out).astype(np.float32)
        self.gradW = np.zeros_like(self.W)
        self.gradb = np.zeros_like(self.b)

    def updateOutput(self, input):
        self.output = input @ self.W.T + self.b
        return self.output

    def updateGradInput(self, input, gradOutput):
        self.gradInput = gradOutput @ self.W
        return self.gradInput

    def accGradParameters(self, input, gradOutput):
        self.gradW += gradOutput.T @ input
        self.gradb += gradOutput.sum(axis=0)

    def getParameters(self):
        return [self.W, self.b]

    def getGradParameters(self):
        return [self.gradW, self.gradb]

    def __repr__(self):
        return f"Linear {self.W.shape[1]} -> {self.W.shape[0]}"


class SoftMax(Module):
    def updateOutput(self, input):
        exp = np.exp(input - input.max(axis=-1, keepdims=True))
        self.output = exp / exp.sum(axis=-1, keepdims=True)
        return self.output

    def updateGradInput(self, input, gradOutput):
        dot = (self.output * gradOutput).sum(axis=-1, keepdims=True)
        self.gradInput = self.output * (gradOutput - dot)
        return self.gradInput


class LogSoftMax(Module):
    def updateOutput(self, input):
        z = input - input.max(axis=-1, keepdims=True)
        self.output = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
        return self.output

    def updateGradInput(self, input, gradOutput):
        self.gradInput = gradOutput - np.exp(self.output) * gradOutput.sum(axis=-1, keepdims=True)
        return self.gradInput


class BatchNormalization(Module):
    EPS = 1e-3

    def __init__(self, alpha=0.0):
        super().__init__()
        self.alpha = alpha
        self.moving_mean = self.moving_variance = None

    def updateOutput(self, input):
        if self.moving_mean is None:
            self.moving_mean = np.zeros(input.shape[-1], dtype=input.dtype)
            self.moving_variance = np.ones_like(self.moving_mean)
        if self.training:
            mean = input.mean(axis=0)
            var = input.var(axis=0)
            self.moving_mean = self.alpha * self.moving_mean + (1 - self.alpha) * mean
            self.moving_variance = self.alpha * self.moving_variance + (1 - self.alpha) * var
        else:
            mean, var = self.moving_mean, self.moving_variance
        self.inv_std = 1 / np.sqrt(var + self.EPS)
        self.output = (input - mean) * self.inv_std
        return self.output

    def updateGradInput(self, input, gradOutput):
        if self.training:
            mean_g = gradOutput.mean(axis=0)
            mean_gx = (gradOutput * self.output).mean(axis=0)
            self.gradInput = (gradOutput - mean_g - self.output * mean_gx) * self.inv_std
        else:
            self.gradInput = gradOutput * self.inv_std
        return self.gradInput


class ChannelwiseScaling(Module):
    def __init__(self, n_out):
        super().__init__()
        self.gamma = np.ones(n_out, np.float32)
        self.beta = np.zeros(n_out, np.float32)
        self.gradGamma = np.zeros_like(self.gamma)
        self.gradBeta = np.zeros_like(self.beta)

    def updateOutput(self, input):
        self.output = input * self.gamma + self.beta
        return self.output

    def updateGradInput(self, input, gradOutput):
        self.gradInput = gradOutput * self.gamma
        return self.gradInput

    def accGradParameters(self, input, gradOutput):
        self.gradGamma += (gradOutput * input).sum(axis=0)
        self.gradBeta += gradOutput.sum(axis=0)

    def getParameters(self):
        return [self.gamma, self.beta]

    def getGradParameters(self):
        return [self.gradGamma, self.gradBeta]


class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        if not 0 <= p <= 1:
            raise ValueError("p must lie in [0,1]")
        self.p = p
        self.mask = None

    def updateOutput(self, input):
        if self.training and self.p > 0:
            if self.p == 1:
                self.mask = np.zeros_like(input)
            else:
                self.mask = (np.random.random(input.shape) >= self.p).astype(input.dtype) / (
                    1 - self.p
                )
            self.output = input * self.mask
        else:
            self.mask = None
            self.output = input
        return self.output

    def updateGradInput(self, input, gradOutput):
        self.gradInput = gradOutput if self.mask is None else gradOutput * self.mask
        return self.gradInput


class ReLU(Module):
    def updateOutput(self, input):
        self.output = np.maximum(input, 0)
        return self.output

    def updateGradInput(self, input, gradOutput):
        self.gradInput = gradOutput * (input > 0)
        return self.gradInput


class LeakyReLU(Module):
    def __init__(self, slope=0.03):
        super().__init__()
        self.slope = slope

    def updateOutput(self, input):
        self.output = np.where(input > 0, input, self.slope * input)
        return self.output

    def updateGradInput(self, input, gradOutput):
        self.gradInput = gradOutput * np.where(input > 0, 1, self.slope).astype(input.dtype)
        return self.gradInput


class ELU(Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def updateOutput(self, input):
        self.output = np.where(input > 0, input, self.alpha * np.expm1(np.minimum(input, 0)))
        return self.output

    def updateGradInput(self, input, gradOutput):
        self.gradInput = gradOutput * np.where(input > 0, 1, self.output + self.alpha)
        return self.gradInput


class SoftPlus(Module):
    def updateOutput(self, input):
        self.output = np.logaddexp(0, input)
        return self.output

    def updateGradInput(self, input, gradOutput):
        self.gradInput = gradOutput * np.exp(-np.logaddexp(0, -input))
        return self.gradInput


class Criterion:
    def __init__(self):
        self.output = self.gradInput = None

    def forward(self, input, target):
        return self.updateOutput(input, target)

    def backward(self, input, target):
        return self.updateGradInput(input, target)

    def updateOutput(self, input, target):
        raise NotImplementedError

    def updateGradInput(self, input, target):
        raise NotImplementedError

    def __repr__(self):
        return type(self).__name__


class MSECriterion(Criterion):
    """Сумма по координатам, среднее по объектам батча."""
    def updateOutput(self, input, target):
        self.output = np.square(input - target).sum() / len(input)
        return self.output

    def updateGradInput(self, input, target):
        self.gradInput = 2 * (input - target) / len(input)
        return self.gradInput


class ClassNLLCriterionUnstable(Criterion):
    EPS = 1e-15

    def updateOutput(self, input, target):
        probs = np.clip(input, self.EPS, 1 - self.EPS)
        self.output = -(target * np.log(probs)).sum() / len(input)
        return self.output

    def updateGradInput(self, input, target):
        probs = np.clip(input, self.EPS, 1 - self.EPS)
        self.gradInput = -target.astype(probs.dtype, copy=False) / (len(input) * probs)
        return self.gradInput


class ClassNLLCriterion(Criterion):
    def updateOutput(self, input, target):
        self.output = -(target * input).sum() / len(input)
        return self.output

    def updateGradInput(self, input, target):
        self.gradInput = -target.astype(input.dtype, copy=False) / len(input)
        return self.gradInput


def parameter_pairs(variables, gradients):
    # Нумерация только обучаемых тензоров. У активаций список пуст.
    if len(variables) != len(gradients):
        raise ValueError("Different numbers of layers")
    for params, grads in zip(variables, gradients):
        if len(params) != len(grads):
            raise ValueError("Different numbers of parameters and gradients")
        for p, g in zip(params, grads):
            if isinstance(p, (list, tuple)):
                yield from parameter_pairs([p], [g])
            else:
                yield p, g


def sgd_momentum(variables, gradients, config, state):
    velocity = state.setdefault("accumulated_grads", {})
    for i, (param, grad) in enumerate(parameter_pairs(variables, gradients)):
        if i not in velocity:
            velocity[i] = np.zeros_like(param)
        v = velocity[i]
        v *= config["momentum"]
        v += config["learning_rate"] * grad
        param -= v


def adam_optimizer(variables, gradients, config, state):
    ms, vs = state.setdefault("m", {}), state.setdefault("v", {})
    state["t"] = state.get("t", 0) + 1
    t = state["t"]
    beta1, beta2 = config["beta1"], config["beta2"]
    # В формуле HW08 поправка смещения входит в шаг, epsilon добавлен к sqrt(v).
    lr_t = config["learning_rate"] * (1 - beta2**t)**0.5 / (1 - beta1**t)
    for i, (param, grad) in enumerate(parameter_pairs(variables, gradients)):
        if i not in ms:
            ms[i], vs[i] = np.zeros_like(param), np.zeros_like(param)
        m, v = ms[i], vs[i]
        m *= beta1
        m += (1 - beta1) * grad
        v *= beta2
        v += (1 - beta2) * np.square(grad)
        param -= lr_t * m / (np.sqrt(v) + config["epsilon"])


class _NumpyConv2d(Module):
    """Кросс-корреляция NCHW: stride=1, нечётное квадратное ядро, SAME padding."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 != 1:
            raise ValueError("Expected a positive odd kernel size")
        self.in_channels, self.out_channels, self.kernel_size = (
            in_channels,
            out_channels,
            kernel_size,
        )
        scale = 1 / np.sqrt(in_channels * kernel_size**2)
        self.W = np.random.uniform(
            -scale, scale, (out_channels, in_channels, kernel_size, kernel_size)
        ).astype(np.float32)
        self.b = np.zeros(out_channels, np.float32)
        self.gradW, self.gradb = np.zeros_like(self.W), np.zeros_like(self.b)

    def windows(self, x):
        k = self.kernel_size
        p = k // 2
        padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
        return np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(2, 3))

    def updateOutput(self, input):
        self.output = np.einsum("nchwuv,ocuv->nohw", self.windows(input), self.W, optimize=True)
        self.output += self.b[None, :, None, None]
        return self.output

    def updateGradInput(self, input, gradOutput):
        flipped = self.W[:, :, ::-1, ::-1]
        self.gradInput = np.einsum(
            "nohwuv,ocuv->nchw", self.windows(gradOutput), flipped, optimize=True
        )
        return self.gradInput

    def accGradParameters(self, input, gradOutput):
        self.gradW += np.einsum("nohw,nchwuv->ocuv", gradOutput, self.windows(input), optimize=True)
        self.gradb += gradOutput.sum(axis=(0, 2, 3))

    def getParameters(self):
        return [self.W, self.b]

    def getGradParameters(self):
        return [self.gradW, self.gradb]


class Conv2d(_NumpyConv2d):
    """Кросс-корреляция как в задании. Без SciPy доступна реализация на NumPy."""

    @staticmethod
    def _correlate(x, weight):
        # x=(N,C,H,W), weight=(O,C,K,L). Сворачиваем также ось каналов.
        from scipy.signal import correlate
        n, _, h, w = x.shape
        o, _, kh, kw = weight.shape
        result = np.empty((n, o, h-kh+1, w-kw+1), dtype=np.result_type(x, weight))
        for i in range(n):
            for j in range(o):
                result[i, j] = correlate(x[i], weight[j], mode="valid", method="direct")[0]
        return result

    def _padded(self, x):
        p = self.kernel_size // 2
        return np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))

    def updateOutput(self, input):
        try:
            self.output = self._correlate(self._padded(input), self.W)
        except ImportError:
            return super().updateOutput(input)
        self.output += self.b[None, :, None, None]
        return self.output

    def updateGradInput(self, input, gradOutput):
        kernel = self.W.transpose(1, 0, 2, 3)[:, :, ::-1, ::-1]
        try:
            self.gradInput = self._correlate(self._padded(gradOutput), kernel)
        except ImportError:
            return super().updateGradInput(input, gradOutput)
        return self.gradInput

    def accGradParameters(self, input, gradOutput):
        # Переставляем оси так, чтобы суммирование шло по объектам батча.
        x = self._padded(input).transpose(1, 0, 2, 3)
        g = gradOutput.transpose(1, 0, 2, 3)
        try:
            dw = self._correlate(x, g)
        except ImportError:
            return super().accGradParameters(input, gradOutput)
        self.gradW += dw.transpose(1, 0, 2, 3)
        self.gradb += gradOutput.sum(axis=(0, 2, 3))


class MaxPool2d(Module):
    def __init__(self, kernel_size):
        super().__init__()
        if not isinstance(kernel_size, (int, np.integer)) or kernel_size <= 0:
            raise ValueError("Expected a positive integer kernel size")
        self.kernel_size = kernel_size

    def updateOutput(self, input):
        k = self.kernel_size
        n, c, h, w = input.shape
        if min(h, w) < k:
            raise ValueError("Pooling window exceeds input")
        oh, ow = h // k, w // k
        blocks = (
            input[:, :, : oh * k, : ow * k].reshape(n, c, oh, k, ow, k).transpose(0, 1, 2, 4, 3, 5)
        )
        flat = blocks.reshape(n, c, oh, ow, k * k)
        self.max_indices = flat.argmax(-1)
        self.output = flat.max(-1)
        return self.output

    def updateGradInput(self, input, gradOutput):
        k = self.kernel_size
        n, c, oh, ow = gradOutput.shape
        flat = np.zeros((n, c, oh, ow, k * k), dtype=gradOutput.dtype)
        np.put_along_axis(flat, self.max_indices[..., None], gradOutput[..., None], axis=-1)
        blocks = flat.reshape(n, c, oh, ow, k, k).transpose(0, 1, 2, 4, 3, 5)
        self.gradInput = np.zeros_like(input)
        self.gradInput[:, :, : oh * k, : ow * k] = blocks.reshape(n, c, oh * k, ow * k)
        return self.gradInput


class Flatten(Module):
    def updateOutput(self, input):
        self.output = input.reshape(len(input), -1)
        return self.output

    def updateGradInput(self, input, gradOutput):
        self.gradInput = gradOutput.reshape(input.shape)
        return self.gradInput
