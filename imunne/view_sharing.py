"""View sharing for radial k-space: each frame borrows spokes from its neighbours."""
import torch


def construct_vs(kspace, traj, nspokes_p_frame=6, adj=9, gap=12, kwic="const"):
    """Build view-shared k-space and trajectory.

    Args:
        kspace: ``[samples, coils, frames, spokes]`` complex tensor.
        traj: ``[frames, 2, spokes * samples]`` trajectory.
        nspokes_p_frame: acquired spokes per frame.
        adj: spokes borrowed from each temporal side, so every output frame holds
            ``nspokes_p_frame + 2 * adj`` spokes.
        gap: width of the k-space centre that shared spokes do not contribute to.
        kwic: ``"const"`` zeroes the centre of shared spokes (KWIC filtering).

    Returns:
        ``(kspace_vs, traj_vs)`` with shapes ``[samples, coils, frames, shared_spokes]``
        and ``[frames, 2, shared_spokes * samples]``.
    """
    traj = traj.reshape(*traj.shape[:2], kspace.shape[3], kspace.shape[0])

    kspace = kspace.reshape(*kspace.shape[:2], -1)
    nspokes = kspace.shape[-1] // nspokes_p_frame
    kspace_vs = torch.zeros(
        *kspace.shape[:2], nspokes, nspokes_p_frame + 2 * adj, dtype=torch.complex64
    ).to(kspace.device)

    traj = traj.permute(1, 3, 0, 2)
    traj = traj.reshape(*traj.shape[:2], -1)
    traj_vs = torch.zeros(*traj.shape[:2], nspokes, nspokes_p_frame + 2 * adj).to(kspace.device)

    for fr in range(kspace_vs.shape[2]):
        kspace_vs[
            :, :, fr, max(adj - nspokes_p_frame * fr, 0): min(kspace_vs.shape[3], kspace.shape[2] - (nspokes_p_frame * fr - adj))
        ] = kspace[
            :, :, max(0, nspokes_p_frame * fr - adj): min(nspokes_p_frame * (fr + 1) + adj, kspace.shape[2])
        ]
        traj_vs[
            :, :, fr, max(adj - nspokes_p_frame * fr, 0): min(traj_vs.shape[3], traj.shape[2] - (nspokes_p_frame * fr - adj))
        ] = traj[
            :, :, max(0, nspokes_p_frame * fr - adj): min(nspokes_p_frame * (fr + 1) + adj, traj.shape[2])
        ]

    if kwic == "const":
        sp_len = kspace_vs.shape[0]
        shared = [list(range(adj)) + list(range(adj + nspokes_p_frame, 2 * adj + nspokes_p_frame))]
        kspace_vs[sp_len // 2 - gap // 2: sp_len // 2 + gap // 2, :, :, shared] = 0
        traj_vs[:, sp_len // 2 - gap // 2: sp_len // 2 + gap // 2, :, shared] = 0

    traj_vs = traj_vs.permute(2, 0, 3, 1)
    traj_vs = traj_vs.reshape(*traj_vs.shape[:2], -1)
    return kspace_vs, traj_vs
