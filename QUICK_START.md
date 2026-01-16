# Quick Start Guide - Setting Up Your API Keys

## 🚀 Quick Setup (3 Steps)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Create Your .env File

**Option A: Use the setup script (Easiest)**
```bash
python setup_env.py
```

**Option B: Manual setup**
1. Copy the example file:
   ```bash
   copy .env.example .env
   ```
   (On Windows PowerShell, use: `Copy-Item .env.example .env`)

2. Edit `.env` and add your API keys

### Step 3: Get Your API Keys

#### OpenAI API Key (Required)
1. Go to https://platform.openai.com/api-keys
2. Sign up/Login
3. Click "Create new secret key"
4. Copy the key
5. Paste in `.env` as `OPENAI_API_KEY=sk-proj-...`

#### Discord/Midjourney Credentials (Required for image generation)
See **API_KEYS_SETUP.md** for detailed instructions on getting Discord credentials.

Quick method:
1. Open Discord in browser
2. Press F12 (Developer Tools)
3. Go to Network tab
4. Type `/imagine` in a Midjourney channel (don't submit)
5. Look for API request and extract values

### Step 4: Run the Application
```bash
python app.py
```

## 📋 What Changed?

Your friend's hardcoded API keys have been removed. Now the app uses environment variables from a `.env` file that you control.

**Files Modified:**
- ✅ `app.py` - Now reads OpenAI key from environment
- ✅ `config.py` - Now reads Discord credentials from environment
- ✅ `requirements.txt` - Added `python-dotenv`

**New Files:**
- ✅ `.env.example` - Template for your API keys
- ✅ `.gitignore` - Prevents committing your `.env` file
- ✅ `API_KEYS_SETUP.md` - Detailed setup instructions
- ✅ `setup_env.py` - Interactive setup script

## 🔒 Security

- ✅ Your `.env` file is in `.gitignore` (won't be committed)
- ✅ Never share your API keys
- ✅ Never commit `.env` to version control

## ❓ Need Help?

1. **Can't find API keys?** → See `API_KEYS_SETUP.md`
2. **Getting errors?** → Check that `.env` file exists and has all required variables
3. **Discord setup confusing?** → The detailed guide in `API_KEYS_SETUP.md` has step-by-step instructions

## 🎯 Next Steps

Once your `.env` is set up:
1. Test with: `python app.py`
2. Try the age verification endpoints (see `AGE_VERIFICATION_GUIDE.md`)
3. Start generating your dataset!

