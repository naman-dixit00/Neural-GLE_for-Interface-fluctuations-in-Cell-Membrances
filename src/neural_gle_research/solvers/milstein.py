# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): ['31:milstein_step']
# Source-faithful extraction. Review dependencies before import.
# ============================================================

def milstein_step(model, q_now, history, dt, dW):

    """
    Diagonal Milstein:

       q_next = q + b dt + sigma dW
                + 0.5 sigma (d sigma/dq)
                  [(dW)^2 - dt]

    Statewise derivative for each independent diagonal noise component.
    """

    q_grad = q_now.detach().clone().requires_grad_(True)

    b, sigma = model.drift_and_diffusion(
        q_grad, history
    )

    derivatives = []

    for i in range(DIM):

        grad_full = torch.autograd.grad(
            sigma[:, i].sum(),
            q_grad,
            retain_graph=(i < DIM - 1),
            create_graph=False
        )[0]

        derivatives.append(grad_full[:, i])

    sigma_prime = torch.stack(
        derivatives, dim=1
    )

    milstein_correction = (
        0.5 * sigma * sigma_prime
        * (dW.square() - dt)
    )

    q_next = (
        q_now
        + b.detach() * dt
        + sigma.detach() * dW
        + milstein_correction.detach()
    )

    return q_next.detach()
