"""HTML builders for the dashboard. Pure functions (no Streamlit) so they can be unit-tested."""
import html


def device_chip(dev: str) -> str:
    return f'<span class="chip {dev}">{dev.upper()}</span>'


def phase_pipeline(phase_devices: str, transfer_note: bool = True) -> str:
    """HTML strip: scan -> join -> tail, each coloured by the device it ran on, with a hand-off marker where it changes."""
    names = ("Scan", "Join", "Tail")
    devs = phase_devices.split(",")
    out = ['<div class="pipe">']
    for i, (n, d) in enumerate(zip(names, devs)):
        if i:
            if devs[i - 1] != d and transfer_note:
                out.append('<div class="arrow xfer">PCIe<br>row ids ➜</div>')
            else:
                out.append('<div class="arrow">➜</div>')
        out.append(f'<div class="stage {d}"><small>{n}</small><b>{d.upper()}</b></div>')
    out.append("</div>")
    return "".join(out)
