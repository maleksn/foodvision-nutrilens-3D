import os
import re
import urllib.request
import urllib.parse
import json

# As-served BULK densities rho_bulk (g / cm^3), inter-granular packing voids INCLUDED.
# Working estimates, including approximate cup-weight conversions.
# Preparation and packing affect bulk density. See README for independent measurement.
# Because voids are already included here, volume_integrator.py does NOT multiply by (1 - Phi).
FOOD_DENSITY_TABLE = {
    # FAO/INFOODS boiled rice (0.73) and boiled with fat (0.70), equal-weight midpoint.
    "cooked rice": 0.715,
    "white rice": 0.715,
    "yellow rice": 0.715,
    "brown rice": 0.82,               # USDA SR Legacy: brown rice, cooked (195 g / 236.588 mL)
    "cooked brown rice": 0.82,
    "rice": 0.715,
    "pasta": 0.59,                    # USDA SR Legacy: pasta, cooked (140 g / 236.588 mL)
    "cooked pasta": 0.59,
    "chicken": 0.95,                  # Solid cooked poultry fillet approximation (vs 0.59 chopped cup)
    "cooked chicken": 0.95,
    "chicken breast": 1.00,           # Solid boneless cooked breast fillet
    "grilled chicken": 1.00,
    "shredded cooked chicken": 0.59,  # USDA SR Legacy: chopped/diced cooked chicken breast (140 g / 236.588 mL)
    "chopped chicken": 0.59,
    "french fries": 0.24,             # FAO/USDA loose cooked french fries (~60 g / metric cup)
    "fries": 0.24,
    "potato": 0.66,                   # USDA SR Legacy: potatoes, boiled (156 g / 236.588 mL)
    "potatoes": 0.66,
    "boiled potato": 0.66,
    "broccoli": 0.66,                 # USDA SR Legacy: broccoli, cooked, drained, chopped (156 g / 236.588 mL)
    "steamed broccoli": 0.66,
    "cooked broccoli": 0.66,
    "raw broccoli": 0.38,             # USDA SR Legacy: broccoli, raw, chopped (91 g / 236.588 mL)
    "chickpeas": 0.69,                # USDA SR Legacy: chickpeas, cooked (164 g / 236.588 mL)
    "cooked chickpeas": 0.69,
    "green beans": 0.53,              # USDA SR Legacy: green beans, cooked (125 g / 236.588 mL); FAO 0.53
    "cooked green beans": 0.53,
    "hummus": 1.04,                   # USDA SR Legacy: hummus, commercial (246 g / 236.588 mL)
    "sauce": 1.05,                    # Aqueous sauce estimate (between hummus 1.04 & dressing 1.10)
    "beef": 1.04,                     # Cooked boneless beef (~245 g / 236.588 mL)
    "steak": 1.04,
    "meat": 1.04,
    "fish": 1.04,                     # Cooked fish/salmon (~245 g / 236.588 mL)
    "salmon": 1.04,
    "salad": 0.06,                    # FAO/INFOODS v2.0: salad, green, leaves, raw (0.06 g/mL)
    "bread": 0.29,                    # FAO/INFOODS v2.0: bread, white, sliced, prepacked (0.29 g/mL)
    "popcorn": 0.034,                 # USDA SR Legacy: popcorn, air-popped (8 g / 236.588 mL)
    "egg": 1.03,                      # USDA SR Legacy: whole egg (243 g / 236.588 mL)
    "default": 0.75
}

# Canonical USDA FoodData Central nutrient IDs
USDA_NUTRIENT_IDS = {
    1008: "calories_per_100g",   # Energy (kcal)
    1003: "protein_per_100g",    # Protein (g)
    1005: "carbs_per_100g",      # Carbohydrate, by difference (g)
    1004: "fat_per_100g",        # Total lipid (fat) (g)
}


def load_api_key():
    if os.environ.get("NUTRILENS_OFFLINE") == "1":
        return None
    key = os.environ.get("USDA_API_KEY")
    if key:
        return key.strip().strip('"').strip("'")

    for path in [".env", "../.env", "/mnt/d/NutriLens_Backend/.env"]:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("USDA_API_KEY="):
                        val = line.split("=", 1)[1].strip().strip('"').strip("'")
                        if val:
                            return val
    return None


def _longest_word_match(table: dict, name: str):
    """Returns value of the longest key matching whole word(s) inside name, or None."""
    name_lower = name.lower().strip()
    if name_lower in table:
        return table[name_lower]
    best_key = None
    for k in table:
        if k == "default":
            continue
        if re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", name_lower):
            if best_key is None or len(k) > len(best_key):
                best_key = k
    return table[best_key] if best_key is not None else None


def get_food_density(food_name: str) -> float:
    val = _longest_word_match(FOOD_DENSITY_TABLE, food_name)
    return val if val is not None else FOOD_DENSITY_TABLE["default"]


STANDARD_NUTRITION_PROFILES = {
    "chicken": {"calories": 165.0, "protein": 31.0, "carbs": 0.0, "fat": 3.6, "desc": "Chicken breast, cooked, skinless"},
    "cooked chicken": {"calories": 165.0, "protein": 31.0, "carbs": 0.0, "fat": 3.6, "desc": "Chicken breast, cooked, skinless"},
    "cooked chicken breast": {"calories": 165.0, "protein": 31.0, "carbs": 0.0, "fat": 3.6, "desc": "Chicken breast, cooked, skinless"},
    "chicken breast": {"calories": 165.0, "protein": 31.0, "carbs": 0.0, "fat": 3.6, "desc": "Chicken breast, cooked, skinless"},
    "shredded cooked chicken": {"calories": 165.0, "protein": 31.0, "carbs": 0.0, "fat": 3.6, "desc": "Chicken breast, shredded cooked"},
    "french fries": {"calories": 196.0, "protein": 2.5, "carbs": 25.0, "fat": 9.5, "desc": "French fries, cooked"},
    "fries": {"calories": 196.0, "protein": 2.5, "carbs": 25.0, "fat": 9.5, "desc": "French fries, cooked"},
    "white rice": {"calories": 130.0, "protein": 2.7, "carbs": 28.2, "fat": 0.3, "desc": "White rice, cooked"},
    "yellow rice": {"calories": 130.0, "protein": 2.7, "carbs": 28.2, "fat": 0.3, "desc": "White rice, cooked (seasoned)"},
    "rice": {"calories": 130.0, "protein": 2.7, "carbs": 28.2, "fat": 0.3, "desc": "White rice, cooked"},
    "cooked rice": {"calories": 130.0, "protein": 2.7, "carbs": 28.2, "fat": 0.3, "desc": "White rice, cooked"},
    "broccoli": {"calories": 35.0, "protein": 2.4, "carbs": 7.2, "fat": 0.4, "desc": "Broccoli, steamed"},
    "steamed broccoli": {"calories": 35.0, "protein": 2.4, "carbs": 7.2, "fat": 0.4, "desc": "Broccoli, steamed"},
    "beef": {"calories": 250.0, "protein": 26.0, "carbs": 0.0, "fat": 15.0, "desc": "Beef steak, cooked"},
    "meat": {"calories": 250.0, "protein": 26.0, "carbs": 0.0, "fat": 15.0, "desc": "Meat, cooked"},
    "fish": {"calories": 170.0, "protein": 22.0, "carbs": 0.0, "fat": 8.0, "desc": "Fish fillet, cooked"},
    "salmon": {"calories": 208.0, "protein": 20.0, "carbs": 0.0, "fat": 13.0, "desc": "Salmon fillet, cooked"},
    "pasta": {"calories": 131.0, "protein": 5.2, "carbs": 25.0, "fat": 1.1, "desc": "Pasta, cooked"},
    "potatoes": {"calories": 87.0, "protein": 1.9, "carbs": 20.0, "fat": 0.1, "desc": "Potatoes, boiled"}
}


def parse_usda_food_nutrients(food_nutrients):
    """
    Extracts Energy (kcal), Protein, Total Carbohydrate, and Total Lipid (fat)
    from a USDA FoodData Central foodNutrients list using canonical nutrient IDs
    (1008, 1003, 1005, 1004) with strict exact-name fallback so fatty-acid
    subcomponents (e.g. saturated/monounsaturated/polyunsaturated/trans) never
    overwrite total fat.
    """
    extracted = {}
    for n in food_nutrients:
        nid = n.get("nutrientId")
        val = n.get("value")
        if val is None:
            continue
        val_f = float(val)
        name = n.get("nutrientName", "").strip().lower()
        unit = n.get("unitName", "").strip().lower()

        if nid in USDA_NUTRIENT_IDS:
            field = USDA_NUTRIENT_IDS[nid]
            # Ensure Energy ID 1008 is in kcal
            if field == "calories_per_100g" and unit and unit != "kcal":
                continue
            if field not in extracted:
                extracted[field] = val_f
            continue

        # Strict exact-name fallback (never substring "fat"!)
        if name == "energy" and unit == "kcal" and "calories_per_100g" not in extracted:
            extracted["calories_per_100g"] = val_f
        elif name == "protein" and "protein_per_100g" not in extracted:
            extracted["protein_per_100g"] = val_f
        elif name == "carbohydrate, by difference" and "carbs_per_100g" not in extracted:
            extracted["carbs_per_100g"] = val_f
        elif name == "total lipid (fat)" and "fat_per_100g" not in extracted:
            extracted["fat_per_100g"] = val_f
    return extracted


def query_usda_nutrients(food_name: str):
    api_key = load_api_key()
    density = get_food_density(food_name)
    fname_clean = food_name.lower().strip()

    base_prof = _longest_word_match(STANDARD_NUTRITION_PROFILES, fname_clean)

    result = {
        "query": food_name,
        "density_g_cm3": density,
        "calories_per_100g": base_prof["calories"] if base_prof else 150.0,
        "protein_per_100g": base_prof["protein"] if base_prof else 10.0,
        "carbs_per_100g": base_prof["carbs"] if base_prof else 15.0,
        "fat_per_100g": base_prof["fat"] if base_prof else 5.0,
        "description": base_prof["desc"] if base_prof else food_name,
        "source": "Standard Nutritional Reference"
    }

    if not api_key:
        return result

    # Avoid duplicating core nouns (e.g. "rice" -> "rice rice"); use official POST JSON search
    # so dataType filters cleanly to SR Legacy, Foundation, and Survey (FNDDS).
    search_term = fname_clean if fname_clean != "rice" else "white rice cooked"
    url = f"https://api.nal.usda.gov/fdc/v1/foods/search?api_key={urllib.parse.quote(api_key)}"
    payload = json.dumps({
        "query": search_term,
        "dataType": ["SR Legacy", "Foundation", "Survey (FNDDS)"],
        "pageSize": 5
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "NutriLens-3D/1.0"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            foods = data.get("foods", [])
            matched_food = None
            if foods:
                # Prefer a result containing the query noun(s) without being an unrelated mixed dish
                tokens = [t for t in re.findall(r"\w+", fname_clean) if len(t) > 2]
                for f in foods:
                    desc = f.get("description", "").lower()
                    if tokens and all(re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", desc) for t in tokens):
                        matched_food = f
                        break
                if matched_food is None:
                    matched_food = foods[0]

                result["description"] = matched_food.get("description", food_name)
                result["source"] = "USDA FoodData Central"
                parsed = parse_usda_food_nutrients(matched_food.get("foodNutrients", []))
                result.update(parsed)
    except Exception as e:
        print(f"Warning: USDA API query for '{food_name}' failed ({e}). Using standard nutrition profile.")

    return result


def calculate_macros(food_name: str, weight_g: float):
    info = query_usda_nutrients(food_name)
    factor = weight_g / 100.0
    return {
        "food": food_name,
        "matched_desc": info["description"],
        "weight_g": round(weight_g, 1),
        "density_g_cm3": info["density_g_cm3"],
        "calories": round(info["calories_per_100g"] * factor, 1),
        "protein_g": round(info["protein_per_100g"] * factor, 1),
        "carbs_g": round(info["carbs_per_100g"] * factor, 1),
        "fat_g": round(info["fat_per_100g"] * factor, 1),
        "source": info["source"]
    }
