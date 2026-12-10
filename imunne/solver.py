"""Unrolled compressed-sensing solver, generic over the MRI forward model."""
import logging

import torch
import torch.nn as nn
from torch.autograd import grad as auto_grad

from imunne.regularizers import TPCA_Regularizer, TTV_Regularizer, TV2D_Regularizer

logger = logging.getLogger(__name__)

UPDATE_RULES = ("blend", "residual")


class CompressedSensing(nn.Module):
    """Conjugate-gradient compressed sensing with optional learned regularisation.

    Args:
        operator: forward model from :mod:`imunne.operators`.
        regs: regularizers (default: temporal total variation). A regularizer in ``output``
            mode with a ``cnn`` contributes the learned step and registers that network here.
        lmbda: base weight for classic regularizers; each is scaled by the image maximum.
        truncate_comp_graph: keep gradients through the last iteration only.
        update_t: run a backtracking line search for the step size.
        update_rule: how an ``output``-mode regularizer enters each update of ``x``:
            ``"blend"``: ``(1 - lambda) * (x + t * d) + lambda * cnn(x)``;
            ``"residual"``: ``x + t * (d - cnn(x))``, which does not use lambda.
        t: step size used unless :meth:`forward` receives ``t_forward``.
        train_t_lmbda: learn ``t`` and the blending ``lambda`` through the last iteration.
    """

    def __init__(
        self,
        operator,
        regs=None,
        lmbda=0.025,
        truncate_comp_graph=False,
        update_t=True,
        update_rule="blend",
        t=0.2,
        train_t_lmbda=False,
    ):
        super().__init__()
        if update_rule not in UPDATE_RULES:
            raise ValueError(f"unknown update_rule {update_rule!r}; expected one of {UPDATE_RULES}")
        self.operator = operator
        self.lmbda_ttv = lmbda
        self.lmbda_pca = lmbda * 0.5
        self.lmbda_tv2d = lmbda * 0
        if regs is None:
            regs = [TTV_Regularizer()]
        self.regs = regs if isinstance(regs, list) else [regs]
        self.alpha = 0.01
        self.beta = 0.6
        self.truncate_comp_graph = truncate_comp_graph
        self.update_t = update_t
        self.update_rule = update_rule
        self.train_t_lmbda = train_t_lmbda

        learned = next((r for r in self.regs if getattr(r, "cnn", None) is not None), None)
        if learned is not None:
            self.cnn = learned.cnn  # registers the network's parameters on this module
        self.lmbda_t = None if learned is None else learned.lmbda
        if train_t_lmbda:
            if learned is None:
                raise ValueError("train_t_lmbda needs a regularizer with a cnn")
            self.t = nn.Parameter(torch.tensor([float(t)]))
            self.lmbda_t = nn.Parameter(torch.tensor([float(learned.lmbda)]))
        else:
            self.t = t

    def calculate_loss(self, *args, include_dc=False, update_weights=False):
        """Regularisation loss, plus the data-consistency term if ``include_dc``.

        Args:
            *args: regularizer arguments; the image always comes first.
            update_weights: rescale classic regularizer weights by the image maximum.
        """
        image = args[0]
        if update_weights:
            with torch.no_grad():
                tmp_max = image.detach().abs().max()
                for reg in self.regs:
                    if isinstance(reg, TTV_Regularizer):
                        reg.set_lmbda(tmp_max * self.lmbda_ttv)
                    elif isinstance(reg, TV2D_Regularizer):
                        reg.set_lmbda(tmp_max * self.lmbda_tv2d)
                    elif isinstance(reg, TPCA_Regularizer):
                        reg.set_lmbda(tmp_max * self.lmbda_pca)
        loss = 0
        for reg in self.regs:
            if reg.mode == "loss":
                loss = loss + reg.lmbda * reg.loss_fct(*args)
        if include_dc:
            loss = loss + self.operator.data_fidelity(image)
        return loss

    def _gradient_needs_graph(self, image):
        """Whether the gradient of the loss can depend on anything trainable.

        From a leaf image, it can only do so through a network inside the loss itself.
        """
        return not image.is_leaf or any(
            reg.mode == "loss" and getattr(reg, "cnn", None) is not None for reg in self.regs
        )

    def _apply_update(self, image, delta_m, t, loss_args):
        """One image update. Learned regularizers see the image from before the step."""
        learned_terms = [
            reg.grad_fct(*loss_args).reshape(image.shape)
            for reg in self.regs if reg.mode == "output"
        ]
        if self.update_rule == "residual":
            if not learned_terms:
                return image + t * delta_m
            for term in learned_terms:
                image = image + t * (delta_m - term)
            return image
        image = image + t * delta_m
        for term in learned_terms:
            image = (1 - self.lmbda_t) * image + self.lmbda_t * term
        return image

    def forward(self, *args, n_iter, x0, t_forward=None, differentiable=False, eps=0,
                verbose=False, show_frame=10):
        """Reconstruct from the initial image ``x0``.

        Args:
            *args: further regularizer arguments after the image.
            n_iter: iterations; ``0`` or ``None`` iterates until the line-search loss drops
                below ``eps``, then returns the image from before that step.
            t_forward: step size for this call, overriding the module's ``t``.
            differentiable: keep the graph (see ``truncate_comp_graph``) so the result can be
                backpropagated into the network and any trainable ``t`` and ``lambda``.
            verbose: plot ``show_frame`` as the reconstruction progresses.

        Returns:
            The reconstructed 2D+t image.
        """
        use_eps = n_iter == 0 or n_iter is None
        if use_eps:
            if not self.update_t:
                raise ValueError("stopping on eps needs the line search (update_t=True)")
            n_iter = 100000
        image = x0
        loss_args = [image, *args[:1]]
        t0 = self.t if t_forward is None else t_forward
        if verbose:
            _show(image, show_frame, "Initial image")

        for i in range(n_iter):
            t = t0
            if not image.requires_grad:
                image.requires_grad = True
            loss = self.calculate_loss(*loss_args, include_dc=True, update_weights=True)
            differentiable_iteration = differentiable and (
                not self.truncate_comp_graph or i == n_iter - 1
            )
            create_graph = differentiable_iteration and self._gradient_needs_graph(image)
            with self.operator.gradient_context(create_graph):
                im_grad, = auto_grad(outputs=loss, inputs=image, create_graph=create_graph)

            for reg in self.regs:
                if reg.mode == "grad":
                    with torch.set_grad_enabled(differentiable_iteration):
                        im_grad += reg.lmbda * reg.grad_fct(*loss_args)

            if i == 0:
                grad = im_grad
                delta_m = -grad
            else:
                previous = grad
                grad = im_grad
                gamma = torch.sum(torch.abs(grad) ** 2) / torch.sum(torch.abs(previous) ** 2)
                delta_m = -grad + gamma * delta_m

            if self.update_t:
                with torch.no_grad():
                    t, t0, converged = self._line_search(
                        image, loss, grad, delta_m, t, t0, args, use_eps, eps
                    )
                if converged:
                    self.image = image.detach().clone()
                    return image

            with torch.set_grad_enabled(differentiable_iteration):
                image = self._apply_update(image, delta_m, t, loss_args)
            loss_args[0] = image
            logger.debug("iteration %d: loss %.8f, t %s", i + 1, loss.detach().item(), t)

            if verbose and i % 5 == 0:
                _show(image, show_frame, f"Iteration {i + 1}")
        self.image = image.detach().clone()
        return image

    def _line_search(self, image, loss, grad, delta_m, t, t0, args, use_eps, eps):
        """Backtracking (Armijo) search; returns ``(t, next initial t, converged)``."""
        grad_desc = torch.mean(torch.real(grad.conj() * delta_m))
        new_args = [image + t * delta_m, *args[:1]]
        new_loss = self.calculate_loss(*new_args, include_dc=True)
        if use_eps and new_loss.item() < eps:
            return t, t0, True
        lower_bound = loss + self.alpha * t * grad_desc
        lsiter = 0
        while new_loss > lower_bound:
            t = self.beta * t
            new_args[0] = image + t * delta_m
            new_loss = self.calculate_loss(*new_args, include_dc=True)
            if use_eps and new_loss.item() < eps:
                return t, t0, True
            if t < 1e-15:
                logger.warning("gradient is not a descent direction; resetting t to %s", t0)
                t = t0
                break
            lsiter += 1
        if lsiter == 0:
            t0 = t0 / self.beta
        if lsiter > 2:
            t0 = t0 * self.beta
        return t, t0, False


def _show(image, frame, title):
    import matplotlib.pyplot as plt  # plotting is optional and only used when verbose

    plt.figure(figsize=(10, 10))
    plt.imshow(image.detach().abs().cpu()[frame].squeeze().T, cmap="gray")
    plt.title(title)
    plt.show()
