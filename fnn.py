import torch, math
from torch import nn
import torch.nn.functional as F
from torch.distributions import Normal, Uniform
from typing import Union, Optional


class Abstract(nn.Module):
    def __init__(self, z: torch.Tensor):
        super(Abstract, self).__init__()
        self.register_buffer('z', z)   # (count,)

    def parameters_wrapper(self, hidden_size, output_size, bias, diago, restr, length):
        if type(hidden_size) is tuple:
            if output_size is not None:
                hidden_size = [*hidden_size, output_size]
        elif output_size is None:
            hidden_size = [hidden_size] * length
        else:
            hidden_size = [hidden_size] * (length - 1) + [output_size]
        if type(bias) is not tuple:
            bias = [bias] * length
        if type(diago) is not tuple:
            diago = [diago] * length
        if type(restr) is not tuple or (None in hidden_size and all(not isinstance(i, tuple) for i in restr)):
            restr = [restr] * length
        return hidden_size, bias, diago, restr

    def extra_repr(self) -> str:
        return 'z_count={}'.format(self.z.shape[0])


class FNN(Abstract):
    def __init__(self, z: torch.Tensor, num_layers: int, input_size: int, hidden_size: Union[int, tuple, None] = None,
                 bias: Union[bool, tuple] = True, hermi: bool = True, diago: Union[bool, int, tuple] = False,
                 restr: Union[bool, int, tuple] = False, real: bool = False, noise: Optional[tuple] = None,
                 drop: float = 0., sigma: float = 0., init_bound: float = 0.1, double: bool = False, retH: bool = False):
        super(FNN, self).__init__(z)
        self.retH = retH
        hidden_size, bias, diago, restr = self.parameters_wrapper(hidden_size, input_size, bias, diago, restr, num_layers)

        self.layers = nn.ModuleList()
        s = input_size
        for hs, b, d, r in zip(hidden_size, bias, diago, restr):
            self.layers.append(GLayer(s, hs, b, hermi, d, r, real, noise, drop, sigma, init_bound, double))
            s = self.layers[-1].size

    def forward(self, g):
        for i in range(len(self.layers) - 1):
            g = self.layers[i](g, self.z)
        return self.layers[-1](g, self.z, retH=self.retH)


class RFNN(Abstract):
    def __init__(self, z: torch.Tensor, num_layers: int, input_size: int, hidden_size: Union[int, tuple, None] = None,
                 bias: Union[bool, tuple] = True, hermi: bool = True, diago: Union[bool, int, tuple] = False,
                 restr: Union[bool, int, tuple] = False, real: bool = False, noise: Optional[tuple] = None,
                 drop: float = 0., sigma: float = 0., init_bound: float = 0.1, double: bool = False, fixed: bool = False):
        super(RFNN, self).__init__(z)
        self.fixed = fixed
        self.hermi = hermi
        if type(diago) is tuple:
            self.diago = diago[0]
            diago = diago[1:]
        else:
            self.diago = diago
        hidden_size, bias, diago, restr = self.parameters_wrapper(hidden_size, input_size, bias, diago, restr, num_layers)

        self.tgt = None

        self.layers = nn.ModuleList()
        s = input_size
        for hs, b, d, r in zip(hidden_size, bias, diago, restr):
            self.layers.append(GLayer(s, hs, b, hermi, d, r, real, noise, drop, sigma, init_bound, double))
            s = self.layers[-1].size

        if not self.fixed:
            self.cdtype = self.layers[0].cdtype
            dtype = self.layers[0].dtype
            bound = init_bound / math.sqrt(input_size)
            if self.diago:
                if self.hermi:
                    self.h0 = nn.Parameter(torch.zeros(input_size, dtype=torch.float64 if double else torch.float32))
                else:
                    self.h0 = nn.Parameter(torch.zeros(input_size, dtype=dtype))
                if type(self.diago) is int:
                    b_index = torch.arange(input_size)
                    if self.diago % 2 == 0:
                        a_float = math.sqrt(input_size)
                        a = int(a_float)
                        if abs(a_float - a) > 1e-6:
                            self.diago -= 1
                    if self.diago == 1:
                        a_index = self.pbc(b_index + 1, input_size)
                        if not self.hermi:
                            a_index = torch.cat((self.pbc(b_index - 1, input_size), a_index))
                    elif self.diago == 3:
                        a_index = torch.cat((self.pbc(b_index + 1, input_size), self.pbc(b_index + 2, input_size)))
                        b_index = b_index.tile(2)
                        if not self.hermi:
                            temp = torch.cat((self.pbc(b_index - 2, input_size), self.pbc(b_index - 1, input_size)))
                            a_index = torch.cat((temp, a_index))
                            b_index = b_index.tile(2)
                    else:
                        x, y = torch.arange(a).tile(a), torch.arange(a).repeat_interleave(a)
                        ix1, iy1 = self.l2c(self.pbc(x + 1, a), y, a), self.l2c(x, self.pbc(y + 1, a), a)
                        if not self.hermi:
                            ix_1, iy_1 = self.l2c(self.pbc(x - 1, a), y, a), self.l2c(x, self.pbc(y - 1, a), a)
                        if self.diago == 2:
                            a_index = torch.cat((ix1, iy1))
                            b_index = b_index.tile(2)
                            if not self.hermi:
                                a_index = torch.cat((ix_1, iy_1, a_index))
                                b_index = b_index.tile(2)
                        elif self.diago == 4:
                            ix1y1 = self.l2c(self.pbc(x + 1, a), self.pbc(y + 1, a), a)
                            ix1y_1 = self.l2c(self.pbc(x + 1, a), self.pbc(y - 1, a), a)
                            a_index = torch.cat((ix1y_1, ix1, ix1y1, iy1))
                            b_index = b_index.tile(4)
                            if not self.hermi:
                                ix_1y_1 = self.l2c(self.pbc(x - 1, a), self.pbc(y - 1, a), a)
                                ix_1y1 = self.l2c(self.pbc(x - 1, a), self.pbc(y + 1, a), a)
                                a_index = torch.cat((ix_1y1, ix_1, ix_1y_1, iy_1, a_index))
                                b_index = b_index.tile(2)
                        else:
                            raise NameError('Wrong diago!')
                    self.h0_idx = (a_index, b_index)
                    self.h0od = nn.Parameter(torch.zeros(len(b_index), dtype=dtype))
                    nn.init.uniform_(self.h0od, -bound, bound)
            elif self.hermi:
                self.h0_idx = tuple(torch.triu_indices(input_size, input_size, offset=1))
                self.h0 = nn.Parameter(torch.zeros(input_size, dtype=torch.float64 if double else torch.float32))
                self.h0od = nn.Parameter(torch.zeros(int(input_size * (input_size - 1) / 2), dtype=dtype))
                nn.init.uniform_(self.h0od, -bound, bound)
            else:
                self.h0 = nn.Parameter(torch.zeros((input_size, input_size), dtype=dtype))
            nn.init.uniform_(self.h0, -bound, bound)

    def l2c(self, x, y, L):
        return x + y * L

    def pbc(self, x, L):
        return x % L

    def z_wrapper(self, z, size):
        return torch.diag_embed(z[:, None].tile(1, size))  # (count, size, size)

    def h_wrapper(self):
        if self.diago:
            b = torch.diag_embed(self.h0.type(self.cdtype))
            if type(self.diago) is int:
                b = b.index_put(self.h0_idx, self.h0od.type(self.cdtype))
                if self.hermi:
                    b = b + b.mH
        elif self.hermi:
            b = torch.diag_embed(self.h0.type(self.cdtype)).index_put(self.h0_idx, self.h0od.type(self.cdtype))
            b = b + b.mH
        else:
            b = self.h0.type(self.cdtype)
        return b

    def init_tgt(self):
        self.tgt = None
        for i in range(len(self.layers) - 1, -1, -1):
            self.tgt = self.layers[i](self.tgt, self.z, rev=True)

    def forward(self, h):
        self.init_tgt()
        h = h + self.tgt
        return h if self.fixed else (h + self.h_wrapper())





'''
    Basic Layers: GLayer, ComplexMSELoss
'''


class GLayer(nn.Module):
    def __init__(self, input_size, output_size: Union[int, None] = None, bias: bool = True, hermi: bool = True,
                 diago: Union[bool, int] = False, restr: Union[bool, int, tuple] = False, real: bool = False,
                 noise: Optional[tuple] = None, drop: float = 0., sigma: float = 0., init_bound: float = 0.1,
                 double: bool = False):
        '''
        :param bias: True: with h_bias, False: without h_bias
        :param hermi: True: hermitian Hamiltonian, False: non-hermitian Hamiltonian
        :param diago: True: diagonal intralayer, False: fc, 1: 1D NN, 2: 2D NN, 3: 1D NNN, 4: 2D NNN
        :param restr: False: fc interlayer, 1: 1D NN, 2: 2D NN, 3: 1D NNN, 4: 2D NNN, tuple: (restr, kernel_size, stride)
        :param real: True: real parameters, False
        :param drop: dropout ratio
        :param sigma: local disorder strength
        :param init_bound: initial bound of parameters
        :param double: True: complex128, False:complex64
        '''
        super(GLayer, self).__init__()
        self.register_buffer('probs', torch.clamp(torch.tensor(1 - drop, dtype=torch.float32), min=0, max=1))
        self.sigma = abs(sigma)
        self.noise = noise if noise is not None and noise[2] > 1e-10 else None
        if output_size is None:
            assert type(restr) is tuple
            self.restr = restr[0]
            self.kernel_size = restr[1]
            self.stride = restr[2] if type(restr[2]) is int else self.kernel_size
            assert self.stride <= self.kernel_size
            if self.restr <= 2:
                a = self.square_check(input_size)
                if a < self.kernel_size:
                    self.restr = False
                    output_size = a
                    b = None
                else:
                    b = self.calculate_output_size(a)
                    output_size = b if self.restr == 1 else b ** 2
            else:
                b = self.square_check(input_size)
                a = self.calculate_output_size_inv(b)
                output_size = a if self.restr == 3 else a ** 2
        else:
            assert type(restr) is int or type(restr) is bool
            a, b = (input_size, output_size) if input_size >= output_size else (output_size, input_size)
            self.restr = restr
        self.fan_in = input_size
        self.size = output_size
        self.hermi = hermi
        self.diago = diago
        self.sanity_check()
        if double:
            self.dtype = torch.float64 if real else torch.complex128
            self.cdtype = torch.complex128
        else:
            self.dtype = torch.float32 if real else torch.complex64
            self.cdtype = torch.complex64
        self.size_check(b, checked=True if type(restr) is tuple else False)

        # Initilizatize t
        if not self.restr:
            self.t = nn.Parameter(torch.zeros((input_size, output_size), dtype=self.dtype))
        else:
            # compute index
            if type(restr) is int:
                a_index = torch.arange(a)
                if self.restr % 2 == 0:
                    a_sqr_float, b_sqr_float = math.sqrt(a), math.sqrt(b)
                    a_sqr_int, b_sqr_int = int(a_sqr_float), int(b_sqr_float)
                    if abs(a_sqr_float - a_sqr_int) > 1e-6 or abs(b_sqr_float - b_sqr_int) > 1e-6:
                        self.restr -= 1
                    else:
                        a, b = a_sqr_int, b_sqr_int
                if self.restr == 3:
                    a_index = a_index.tile(3)
                elif self.restr == 4:
                    a_index = a_index.tile(5)
                b_index = self.calculate_b_index(a, b)
                if self.restr == 3:
                    b_index = torch.cat((b_index, self.pbc(b_index - 1, b), self.pbc(b_index + 1, b)))
                elif self.restr % 2 == 0:
                    x, y = b_index.tile(a), b_index.repeat_interleave(a)
                    b_index = self.l2c(x, y, b)
                    if self.restr == 4:
                        index1 = self.l2c(self.pbc(x - 1, b), y, b)
                        index2 = self.l2c(x, self.pbc(y - 1, b), b)
                        index3 = self.l2c(self.pbc(x + 1, b), y, b)
                        index4 = self.l2c(x, self.pbc(y + 1, b), b)
                        b_index = torch.cat((b_index, index1, index2, index3, index4))
            else:
                b_index = torch.arange(b).repeat_interleave(self.kernel_size)
                a_index = [torch.arange(self.kernel_size)]
                for _ in range(1, b):
                    a_index.append(a_index[-1] + self.stride)
                a_index = torch.cat(a_index, dim=0)
                tail = a - (b - 1) * self.stride - self.kernel_size
                if tail < 0:
                    a_index, b_index = a_index[:tail], b_index[:tail]
                length = len(a_index)
                if self.restr % 2 == 0:
                    a_index = self.l2c(a_index.tile(length), a_index.repeat_interleave(length), a)
                    b_index = self.l2c(b_index.tile(length), b_index.repeat_interleave(length), b)
            self.t_index = (a_index, b_index) if input_size >= output_size else (b_index, a_index)
            self.t = nn.Parameter(torch.zeros(len(a_index), dtype=self.dtype))
        gain = nn.init.calculate_gain('leaky_relu', math.sqrt(5))
        std = gain / math.sqrt(input_size)
        bound = math.sqrt(3.0) * std * init_bound
        nn.init.uniform_(self.t, -bound, bound)

        # Initilizatize h
        if bias:
            bound = init_bound / math.sqrt(input_size)
            if self.diago:
                if self.hermi:
                    self.h = nn.Parameter(torch.zeros(self.size, dtype=torch.float64 if double else torch.float32))
                else:
                    self.h = nn.Parameter(torch.zeros(self.size, dtype=self.dtype))
                if type(self.diago) is int:
                    b_index = torch.arange(self.size)
                    if self.diago % 2 == 0:
                        a_float = math.sqrt(self.size)
                        a = int(a_float)
                        if abs(a_float - a) > 1e-6:
                            self.diago -= 1
                    if self.diago == 1:
                        a_index = self.pbc(b_index + 1, self.size)
                        if not self.hermi:
                            a_index = torch.cat((self.pbc(b_index - 1, self.size), a_index))
                    elif self.diago == 3:
                        a_index = torch.cat((self.pbc(b_index + 1, self.size), self.pbc(b_index + 2, self.size)))
                        b_index = b_index.tile(2)
                        if not self.hermi:
                            temp = torch.cat((self.pbc(b_index - 2, self.size), self.pbc(b_index - 1, self.size)))
                            a_index = torch.cat((temp, a_index))
                            b_index = b_index.tile(2)
                    else:
                        x, y = torch.arange(a).tile(a), torch.arange(a).repeat_interleave(a)
                        ix1, iy1 = self.l2c(self.pbc(x + 1, a), y, a), self.l2c(x, self.pbc(y + 1, a), a)
                        if not self.hermi:
                            ix_1, iy_1 = self.l2c(self.pbc(x - 1, a), y, a), self.l2c(x, self.pbc(y - 1, a), a)
                        if self.diago == 2:
                            a_index = torch.cat((ix1, iy1))
                            b_index = b_index.tile(2)
                            if not self.hermi:
                                a_index = torch.cat((ix_1, iy_1, a_index))
                                b_index = b_index.tile(2)
                        elif self.diago == 4:
                            ix1y1 = self.l2c(self.pbc(x + 1, a), self.pbc(y + 1, a), a)
                            ix1y_1 = self.l2c(self.pbc(x + 1, a), self.pbc(y - 1, a), a)
                            a_index = torch.cat((ix1y_1, ix1, ix1y1, iy1))
                            b_index = b_index.tile(4)
                            if not self.hermi:
                                ix_1y_1 = self.l2c(self.pbc(x - 1, a), self.pbc(y - 1, a), a)
                                ix_1y1 = self.l2c(self.pbc(x - 1, a), self.pbc(y + 1, a), a)
                                a_index = torch.cat((ix_1y1, ix_1, ix_1y_1, iy_1, a_index))
                                b_index = b_index.tile(2)
                        else:
                            raise NameError('Wrong diago!')
                    self.h_idx = (a_index, b_index)
                    self.hod = nn.Parameter(torch.zeros(len(b_index), dtype=self.dtype))
                    nn.init.uniform_(self.hod, -bound, bound)
                else:
                    self.register_parameter('hod', None)
            elif self.hermi:
                self.h_idx = tuple(torch.triu_indices(self.size, self.size, offset=1))
                self.h = nn.Parameter(torch.zeros(self.size, dtype=torch.float64 if double else torch.float32))
                self.hod = nn.Parameter(torch.zeros(int(self.size * (self.size - 1) / 2), dtype=self.dtype))
                nn.init.uniform_(self.hod, -bound, bound)
            else:
                self.h = nn.Parameter(torch.zeros((self.size, self.size), dtype=self.dtype))
                self.register_parameter('hod', None)
            nn.init.uniform_(self.h, -bound, bound)
            # nn.init.zeros_(self.h)
        else:
            self.register_parameter('h', None)
            self.register_parameter('hod', None)

    def sanity_check(self):
        if type(self.diago) is not bool:
            assert self.diago in (1, 2, 3, 4)
        if type(self.restr) is bool:
            assert self.restr == False
        else:
            assert self.restr in (1, 2, 3, 4)

    def size_check(self, b, checked=False):
        if type(self.restr) is int and not checked:
            if b <= 3:
                if self.restr > 2:
                    self.restr = False
            elif b <= 4:
                if self.restr == 4:
                    self.restr = False
        if type(self.diago) is int:
            if self.size <= 3:
                self.diago = False
            elif self.size <= 5:
                if self.diago > 1:
                    self.diago = False
            elif self.size <= 9:
                if self.diago == 4:
                    self.diago = False

    def square_check(self, input_size):
        if self.restr % 2 == 0:
            a_sqr_float = math.sqrt(input_size)
            a_sqr_int = int(a_sqr_float)
            if abs(a_sqr_float - a_sqr_int) > 1e-6:
                self.restr -= 1
                return input_size
            else:
                return a_sqr_int
        else:
            return input_size

    def calculate_output_size(self, input_size):
        return math.ceil((input_size - self.kernel_size) / self.stride + 1)

    def calculate_output_size_inv(self, input_size):
        return (input_size - 1) * self.stride + self.kernel_size

    def divide_b_into_a(self, a, b):
        q = a // b
        if a % b == 0:
            return b, q, 0, 0
        else:
            x = (a - b) // q
            return x, q + 1, a - (q + 1) * x, b - x

    def calculate_b_index(self, a, b):
        b_index, start = [], 0
        while b > 0:
            x, num, a, b = self.divide_b_into_a(a, b)
            end = start + x
            b_index.append(torch.arange(start, end).repeat_interleave(num))
            start = end
        return torch.cat(b_index, dim=0)

    def pbc(self, x, L):
        return x % L

    def l2c(self, x, y, L):
        return x + y * L

    def t_weight(self):
        if self.restr:
            return torch.zeros((self.fan_in, self.size), dtype=self.cdtype, device=self.t.device).index_put(
                self.t_index, self.noise_wrap(self.t).type(self.cdtype))
        else:
            return self.noise_wrap(self.t).type(self.cdtype)

    def z_bias(self, z):
        return torch.diag_embed(z[:, None].tile(1, self.size))   # (count, size, size)

    def h_bias(self):
        if self.h is None: return None
        if self.diago:
            b = torch.diag_embed(self.noise_wrap(self.h).type(self.cdtype))
            if type(self.diago) is int:
                b = b.index_put(self.h_idx, self.noise_wrap(self.hod).type(self.cdtype))
                if self.hermi:
                    b = b + b.mH
        elif self.hermi:
            b = torch.diag_embed(self.noise_wrap(self.h).type(self.cdtype)).index_put(self.h_idx, self.noise_wrap(self.hod).type(self.cdtype))
            b = b + b.mH
        else:
            b = self.noise_wrap(self.h).type(self.cdtype)
        return b

    def noise_wrap(self, x):  # self.noise = (True/False: times/add, True/False: normal/uniform, strength)
        if self.noise is None:
            return x
        elif self.noise[0]:
            if self.noise[1]:
                return x + x * torch.normal(mean=0., std=self.noise[2], size=x.shape, device=x.device)
            else:
                return x + x * (2 * torch.rand(x.shape, device=x.device) - 1) * self.noise[2]
        elif self.noise[1]:
            return x + torch.normal(mean=0., std=self.noise[2], size=x.shape, device=x.device, dtype=x.dtype)
        else:
            c = 1 if x.dtype in (torch.float32, torch.float64) else 1 + 1j
            return x + (2 * torch.rand_like(x) - c) * self.noise[2]

    def train_wrap(self, tw, hb):
        if self.training:
            if hb is not None and self.sigma > 1e-10:
                hb = hb + torch.diag_embed(torch.normal(mean=0., std=self.sigma, size=(self.size,), device=hb.device))
            if self.probs < 1 - 1e-10:
                mask = torch.bernoulli(self.probs.expand((1, self.size))) / torch.sqrt(self.probs)
                tw = tw * mask.tile((self.fan_in, 1))
                # hb = hb * torch.matmul(mask.T, mask) / torch.sqrt(self.probs)
        return tw, hb

    def rev_tgt(self, tgt, z, tw, hb):
        if tgt is None:
            if hb is None:
                return tw @ (self.z_bias(z)).inverse() @ tw.mH
            else:
                return tw @ (self.z_bias(z) - hb).inverse() @ tw.mH
        elif hb is None:
            return tw @ (self.z_bias(z) - tgt).inverse() @ tw.mH
        else:
            return tw @ (self.z_bias(z) - hb - tgt).inverse() @ tw.mH

    def forward(self, g, z, rev=False, retH=False):
        tw, hb = self.train_wrap(self.t_weight(), self.h_bias())
        if rev: return self.rev_tgt(g, z, tw, hb)
        H = tw.mH @ g @ tw
        if hb is not None: H = H + hb
        return H if retH else (self.z_bias(z) - H).inverse()

    def extra_repr(self) -> str:
        try:
            restr_str = f'({self.restr},{self.kernel_size},{self.stride})'
        except AttributeError:
            restr_str = f'{self.restr}'
        return (f'input_size={self.fan_in}, output_size={self.size}, bias={self.h is not None}, restr={restr_str}, '
                f'diago={self.diago}, hermi={self.hermi}, noise={self.noise}, dropout={self.dropout:.3e}, '
                f'disorder=(0, {self.disorder[1]:.3e}), dtype={self.dtype}')

    @property
    def dropout(self):
        return 1 - self.probs.item()

    @property
    def disorder(self):
        return (0., self.sigma)


class ComplexMSELoss(nn.MSELoss):
    def __init__(self, size_average=None, reduce=None, reduction: str = 'mean') -> None:
        super(ComplexMSELoss, self).__init__(size_average, reduce, reduction)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r = F.mse_loss(input.real, target.real, reduction=self.reduction)
        i = F.mse_loss(input.imag, target.imag, reduction=self.reduction)
        return r + i


class ComplexCSLoss(nn.Module):
    def __init__(self, eps: float = 1e-8) -> None:
        super(ComplexCSLoss, self).__init__()
        self.eps = eps

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        input, target = input.flatten(start_dim=-2), target.flatten(start_dim=-2)  # (bz, M, count, xx), (M, count, xx)
        inner_product = (input * target.conj()).real.sum(dim=-1)  # (bz, M, count)
        norms = torch.clamp(input.norm(dim=-1) * target.norm(dim=-1), min=self.eps)  # (bz, M, count)
        return (1. - inner_product / norms).sum()


class ComplexRLTLoss(nn.Module):
    def __init__(self, stop_eta_grad: bool = False, eps: float = 1e-8) -> None:
        super(ComplexRLTLoss, self).__init__()
        self.stop_eta_grad = stop_eta_grad
        self.eps = eps

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        input, target = input.flatten(start_dim=-2), target.flatten(start_dim=-2)  # (bz, M, count, xx), (M, count, xx)
        t_sqr = torch.clamp(target.norm(dim=-1), min=self.eps).pow(2)  # (M, count)
        if self.stop_eta_grad:
            inner_product = (input.detach() * target.conj()).real.sum(dim=-1).mean(dim=-1, keepdim=True)  # (bz, M, 1)
        else:
            inner_product = (input * target.conj()).real.sum(dim=-1).mean(dim=-1, keepdim=True)  # (bz, M, 1)
        eta = torch.clamp(inner_product / t_sqr.mean(dim=-1, keepdim=True), min=self.eps)  # (bz, M, 1)
        return ((input - eta.unsqueeze(-1) * target).norm(dim=-1).pow(2) / eta.pow(2) / t_sqr).sum()


