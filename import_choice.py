import gc
import torch


def get_gradient_importance(model_s, gradient_importance, args):
    if args.import_choice == "grad_param":
        for name, param in model_s.named_parameters():
            if name in gradient_importance:
                gradient_importance[name] += (param.grad.clone() * param.data.clone()).detach()

    elif args.import_choice == "grad":
        for name, param in model_s.named_parameters():
            if name in gradient_importance:
                gradient_importance[name] += param.grad.clone().detach()

    elif args.import_choice == "Hessian_param":
        for name, param in model_s.named_parameters():
            if name in gradient_importance:
                grad = param.grad
                h_diag = torch.autograd.grad(
                    grad, param,
                    grad_outputs=torch.ones_like(grad),
                    retain_graph=True,
                    create_graph=False
                )[0]  # 这是 H_ii 对角线近似
                gradient_importance[name] += (0.5 * (h_diag * param.data**2).clone()).detach()


    elif args.import_choice == "Hessian":
        for name, param in model_s.named_parameters():
            if name in gradient_importance:
                grad = param.grad
                h_diag = torch.autograd.grad(
                    grad, param,
                    grad_outputs=torch.ones_like(grad),
                    retain_graph=True,
                    create_graph=False
                )[0]  # 这是 H_ii 对角线近似
                gradient_importance[name] += h_diag.clone().detach()

    # elif args.import_choice in ["Hessian", "Hessian_param"]:
    #     grads = torch.autograd.grad(loss, [p for p in model_s.parameters() if p.requires_grad], create_graph=True)
    #     for (name, param), grad in zip(model_s.named_parameters(), grads):
    #         if name in gradient_importance and grad is not None:

    #             noise = torch.randn_like(grad)
    #             Hv = torch.autograd.grad(grad, param, grad_outputs=noise, retain_graph=False)[0]
    #             h_diag_approx = (Hv * noise).detach()

    #             if args.import_choice == "Hessian_param":
    #                 h_diag_approx = 0.5 * h_diag_approx * (param.data**2)

    #             gradient_importance[name] += h_diag_approx

    #             del grad, Hv, h_diag_approx, noise

    #             gc.collect()

    