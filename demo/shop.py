"""Small functions to generate tests for in the live demo. Use your own file too."""


def discount_price(price, percent):
    """Return price reduced by percent. Raises ValueError unless 0 <= percent <= 100."""
    if percent < 0 or percent > 100:
        raise ValueError("percent must be between 0 and 100")
    return round(price * (100 - percent) / 100, 2)


def shipping_band(weight_kg):
    """Return 'light' under 1 kg, 'standard' under 20 kg, otherwise 'freight'."""
    if weight_kg < 1:
        return "light"
    if weight_kg < 20:
        return "standard"
    return "freight"


def grade(marks):
    if marks >= 90:
        return "A"
    if marks >= 75:
        return "B"
    if marks >= 50:
        return "C"
    return "F"
