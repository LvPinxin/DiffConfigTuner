from __future__ import annotations

import torch


def fit_matern_model_list(train_x: torch.Tensor, train_y: torch.Tensor):
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.model_list_gp_regression import ModelListGP
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.mlls import SumMarginalLogLikelihood

    models = []
    for i in range(train_y.shape[-1]):
        covar = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=train_x.shape[-1]))
        model = SingleTaskGP(train_x, train_y[:, i : i + 1], covar_module=covar)
        models.append(model)
    model_list = ModelListGP(*models)
    mll = SumMarginalLogLikelihood(model_list.likelihood, model_list)
    fit_gpytorch_mll(mll)
    return model_list


def standardize_y(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = y.mean(dim=0, keepdim=True)
    std = y.std(dim=0, keepdim=True).clamp_min(1e-8)
    return (y - mean) / std, mean, std
