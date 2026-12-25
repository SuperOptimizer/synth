/* labels.h: the bits of a box's m.u8 (docs/interfaces.md) */
#pragma once
enum {
    LM_SHEET = 1,     /* papyrus */
    LM_TOUCH_IN = 2,  /* touches the next sheet on its recto side */
    LM_TOUCH_OUT = 4, /* verso */
    LM_FUSED = 8,     /* grown together with what it touches */
    LM_PARTED = 16,   /* its layers have parted here; without LM_SHEET: the air between them */
    LM_CRUSHED = 32,
    LM_FLAKE = 64,    /* a loose piece: papyrus, no turn */
    LM_MISSING = 128, /* the sheet's place, but the papyrus is gone */
    LM_HOLE = LM_SHEET | LM_MISSING   /* both: inside a sheet's body, but no material here: a hole, or low ground between ribbons. (m & LM_HOLE) == LM_SHEET: papyrus indeed */
};
