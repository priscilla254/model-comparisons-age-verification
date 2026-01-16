# How the Prompt is Built

This document explains the step-by-step process of how `compile_prompt.py` builds a prompt from wildcard files.

## Overview Flow

```
1. Initialize → Load ethnicities & genders from files
2. Discover → Find all wildcard files recursively
3. Filter → Match files to ethnicity/gender criteria
4. Group → Organize files by category
5. Select → Pick one option from each category
6. Combine → Join all selections into final prompt
```

## Detailed Step-by-Step Process

### Step 1: Initialization
When you create a `PromptCompiler` instance:

```python
compiler = PromptCompiler()
```

**What happens:**
- Reads `wildcards/ethnicities.txt` → Stores list of available ethnicities
- Reads `wildcards/gender` → Stores list of available genders
- Discovers all wildcard files in the directory
- Builds dynamic mappings between ethnicity strings and filename patterns

### Step 2: File Discovery
`discover_wildcard_files()` scans the `wildcards/` directory recursively:

```
wildcards/
├── accessories_female
├── accessories_male
├── clothing_female.txt
├── clothing_male.txt
├── ethnicities.txt (skipped - reference file)
├── gender (skipped - reference file)
├── hairstyles/
│   ├── african_female_hair.txt
│   ├── eastAsian_male_hair.txt
│   └── ...
└── ...
```

**Result:** Gets a list of all wildcard files (both `.txt` and files without extensions)

### Step 3: Filtering Files
When you call `compile_prompt(ethnicity='Black or African descent', gender='male')`:

**3.1 Check each file:**
- Does filename contain `_male` or `_female`? → Gender-specific file
- Does filename contain ethnicity pattern (e.g., `african`, `european`)? → Ethnicity-specific file
- If file is gender/ethnicity-specific → Must match BOTH filters to be included
- Is file generic? → Always included (if `include_all=True`)

**3.2 Examples** (with filter: `ethnicity='Black or African descent', gender='male'`):
- ❌ `african_female_hair.txt` → Specific to BOTH ethnicity (african) AND gender (female). Matches ethnicity filter ✓ but NOT gender filter ✗ (filter wants 'male', file has 'female')
- ✅ `african_male_hair.txt` → Specific to BOTH ethnicity (african) AND gender (male). Matches BOTH ethnicity filter ✓ AND gender filter ✓
- ✅ `lighting.txt` → Generic file, not specific to ethnicity/gender, always included
- ❌ `european_male_hair.txt` → Specific to BOTH ethnicity (european) AND gender (male). Matches gender filter ✓ but NOT ethnicity filter ✗ (filter wants 'Black or African descent' → 'african' pattern, file has 'european')

### Step 4: Grouping by Category
Files are grouped by their "category" (what they describe):

**Category Extraction:**
- `african_male_hair.txt` → Category: `hair`
- `clothing_female.txt` → Category: `clothing`
- `accessories_male` → Category: `accessories`
- `lighting.txt` → Category: `lighting`

**Result:** Dictionary like:
```python
{
    'hair': [Path('hairstyles/african_male_hair.txt')],
    'clothing': [Path('clothing_male.txt')],
    'accessories': [Path('accessories_male')],
    'lighting': [Path('lighting.txt')],
    'face_shape': [Path('face_shape')],
    ...
}
```

### Step 5: Selecting Options

For each category, the system:

**5.1 Prioritizes specific files:**
- If category has multiple files (e.g., `clothing_female.txt` and `clothing_male.txt`)
- Tries to find one that matches both ethnicity AND gender filters
- Falls back to any file in the category if no perfect match

**5.2 Loads file contents:**
```python
# Example: accessories_male file contains:
# simple eyeglasses
# black rectangular eyeglasses
# no eyeglasses
# ...
```

**5.3 Randomly selects ONE option:**
- Picks a random line from the file
- Example: `random.choice(['simple eyeglasses', 'black rectangular eyeglasses', ...])`
- Result: `"black rectangular eyeglasses"`

### Step 6: Building the Prompt

**6.1 Special handling for hairstyles:**
- If ethnicity/gender are specified, tries to find matching hair file first
- Example: `ethnicity='Black or African descent'` + `gender='male'`
- Finds: `african_male_hair.txt`
- Randomly selects: `"short afro"`
- Adds to prompt parts: `["short afro"]`

**6.2 Process remaining categories:**
- For each category (accessories, clothing, lighting, face_shape, etc.)
- Selects one file → Loads options → Picks one randomly
- Adds to prompt parts

**6.3 Example building:**
```python
prompt_parts = [
    "short afro",                          # from hair category
    "black rectangular eyeglasses",        # from accessories category
    "bomber jacket",                       # from clothing category
    "overhead fluorescent lighting",       # from lighting category
    "oval facial structure",               # from face_shape category
    "almond-shaped eyes",                  # from eye_shape category
    ...
]
```

**6.4 Join into final prompt:**
```python
prompt = ', '.join(prompt_parts)
# Result:
# "short afro, black rectangular eyeglasses, bomber jacket, overhead fluorescent lighting, oval facial structure, almond-shaped eyes, ..."
```

## Example: Complete Flow

### Input:
```python
compiler.compile_prompt(
    ethnicity='Black or African descent',
    gender='male'
)
```

### Process:

1. **Files discovered:** All wildcard files found

2. **Files filtered:**
   - ✅ `african_male_hair.txt` → Matches
   - ✅ `accessories_male` → Matches
   - ✅ `clothing_male.txt` → Matches
   - ✅ `lighting.txt` → Generic, included
   - ❌ `european_female_hair.txt` → Filtered out

3. **Files grouped:**
   ```
   hair: [african_male_hair.txt]
   accessories: [accessories_male]
   clothing: [clothing_male.txt]
   lighting: [lighting.txt]
   face_shape: [face_shape]
   ...
   ```

4. **Options selected:**
   - Hair: "short afro"
   - Accessories: "black rectangular eyeglasses"
   - Clothing: "bomber jacket"
   - Lighting: "overhead fluorescent lighting"
   - Face shape: "oval facial structure"
   - ... (one from each category)

5. **Final prompt:**
   ```
   "short afro, black rectangular eyeglasses, bomber jacket, overhead fluorescent lighting, oval facial structure, ..."
   ```

## Key Features

1. **One option per category:** Ensures diversity (one hairstyle, one clothing item, etc.)

2. **Smart matching:** Prioritizes ethnicity/gender-specific files when available

3. **Random selection:** Each option is randomly chosen from its file

4. **Generic fallback:** If specific file not found, uses generic files

5. **Comma-separated:** Final prompt uses comma + space between parts

## Categories Discovered

The system automatically discovers categories from your file structure:
- `hair` - Hairstyles
- `clothing` - Clothing items
- `accessories` - Accessories
- `lighting` - Lighting conditions
- `face_shape` - Face shapes
- `eye_shape` - Eye shapes
- `eyebrows` - Eyebrow styles
- `nose` - Nose features
- `lips` - Lip features
- `jawline` - Jawline features
- `cheeks` - Cheek features
- `facial_skin_texture` - Skin texture
- `environments` - Background environments
- `physical_build` - Body build
- `male_facial_hair` - Facial hair (male only)
- ... and more

## File Caching

Files are loaded once and cached for performance:
- First access: Reads file from disk
- Subsequent access: Returns cached version
- Improves speed when compiling multiple prompts

