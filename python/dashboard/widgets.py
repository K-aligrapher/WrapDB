"""HTML builders for the dashboard. Pure functions (no Streamlit) so they can be unit-tested."""


def device_chip(dev: str) -> str:
    return f'<span class="chip {dev}">{dev.upper()}</span>'
