"""Verify the US disc's end cards by their displayed text, outside policy inference."""

from hashlib import sha256

# The LEVEL COMPLETE heading stays fixed above the changing score and animation.
LEVEL_COMPLETE = "3507f59ccac32d93f42687acf105ad5435d361a6a16ec37356c03ea72614ba03"


def level_complete(image):
    if image is None or image.shape != (240, 350, 3):
        return False
    return sha256(image[12:38, 88:276].tobytes()).hexdigest() == LEVEL_COMPLETE


# Digests of the rendered title region, from the game's own credits.
# Neither the explorer's movement selector nor the playing network uses these.
CARDS = {
    "717a393ecad0953ec5551d1a4e316265fd388015726b7dfc38d18a5ccd97ed00": "credits",
    "c025ef8c0d3c1652317171b495d1fd31ab6c11e08087b8adf0b736ccb15afcdc": "the_end",
}


def card(world, image):
    if world.mode != 4 or image is None or image.shape != (240, 350, 3):
        return None
    return CARDS.get(sha256(image[97:140, 108:255].tobytes()).hexdigest())
