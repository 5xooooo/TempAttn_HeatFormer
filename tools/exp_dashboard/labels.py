"""
Display names for experiments, built from their settings so that two names side by side show what differs:

    <group> [<cams>鏡頭] T<T>×<gap>s <attn|無attn>[(lr×k)] 平滑<w> [+view dropout] [seed<k>]     sequence models
    <group> [<cams>鏡頭] 隨機<n>幀 <attn|無attn> <steps>k步                                        random-frame models
    <name of the base model> + 高斯平滑 σ<s>                                                     post-processing

group: A = official weights and windows of consecutive frames, B = continued from baseline_v3, 舊 = random frames.
Cameras are named only when not 3, the seed only when not 0. Used by tools/exp_dashboard and the Excel workbook.
"""


def display_name(init, cams, T, gap_s, attention, lr_mult=None, smooth=0, view_dropout=0, steps=None,
                 frames_per_step=None, seed=0):
    seq = bool(T) and T > 1 and isinstance(gap_s, (int, float))
    parts = ['B' if init == 'baseline_v3' else ('A' if seq else '舊')]
    if cams and int(cams) != 3:
        parts.append(f'{int(cams)}鏡頭')
    parts.append(f'T{int(T)}×{gap_s:g}s' if seq else f'隨機{frames_per_step}幀')
    att = 'attn' if attention else '無attn'
    if attention and lr_mult not in (None, 1, 1.0):
        att += f'(lr×{lr_mult:g})'
    parts.append(att)
    if seq:
        parts.append(f'平滑{float(smooth or 0):g}')
    elif steps:
        parts.append(f'{steps / 1000:g}k步')
    if view_dropout:
        parts.append('+view dropout')
    if seed:
        parts.append(f'seed{seed}')
    return ' '.join(parts)


def gauss_name(base_label, sigma):
    return f'{base_label} + 高斯平滑 σ{float(sigma):g}'
