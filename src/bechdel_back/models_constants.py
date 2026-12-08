ANALYZE_SYNOPSIS = False
ANALYZE_KEYWORDS = False
ANALYZE_CAST_GENDER = False
CAST_GENDER_MAX_COUNT = 4

COLUMNS_OF_INTEREST = [
    "year",
    "rating_global",
    "cast_female_ratio",
    "female_count_top5",
    "lead_female",
    "director_female_ratio",
    "writer_female_ratio",
    "description",
    "bechdel_pass",
    "bechdel_rating",
]
if ANALYZE_KEYWORDS:
    COLUMNS_OF_INTEREST.extend([f"keyword_encoding_{col}" for col in range(5)])

if ANALYZE_CAST_GENDER:
    COLUMNS_OF_INTEREST.extend([f"cast_{col}_is_female" for col in range(CAST_GENDER_MAX_COUNT)])

TARGET_BINARY_COLUMN = "bechdel_pass"
TARGET_MULTICLASS_COLUMN = "bechdel_rating"
TARGET_COLUMNS = [TARGET_BINARY_COLUMN, TARGET_MULTICLASS_COLUMN]
