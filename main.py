from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
import asyncio
import json
import os
from datetime import datetime
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeout
import re
import uuid
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ===== IMPORTANT: PUT YOUR OPENAI API KEY HERE =====
OPENAI_API_KEY = ""
# Example: OPENAI_API_KEY = "sk-proj-abc123..."
# Get your API key from: https://platform.openai.com/api-keys
# ===================================================

# Initialize OpenAI client only if key is set 
openai_client = None
if OPENAI_API_KEY and OPENAI_API_KEY != "PUT_YOUR_OPENAI_API_KEY_HERE":
    try:
        from openai import AsyncOpenAI
        openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
        logger.info("✅ OpenAI client initialized successfully")
    except ImportError:
        logger.error("❌ OpenAI library not installed. Run: pip install openai")
    except Exception as e:
        logger.error(f"❌ Error initializing OpenAI: {str(e)}")

app = FastAPI(
    title="Instagram Reels Scraper API with AI Content Generator",
    description="API for scraping Instagram reels with AI-based profile scoring and content generation",
    version="2.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory storage for job status
jobs_storage = {}

# Pydantic models
class ScraperConfig(BaseModel):
    username: str = Field(..., description="Instagram username")
    password: str = Field(..., description="Instagram password")
    keyword: str = Field(..., description="Search keyword")
    max_profiles: int = Field(10, ge=1, le=50, description="Maximum profiles to scrape")
    max_reels_per_profile: int = Field(20, ge=1, le=100, description="Maximum reels per profile")
    min_relevance_score: int = Field(30, ge=0, le=100, description="Minimum relevance score")
    use_autosuggest: bool = Field(True, description="Use Instagram autosuggest API")
    headless: bool = Field(True, description="Run browser in headless mode")
    generate_ai_content: bool = Field(False, description="Generate AI captions, keywords, and hashtags for reels")

class ReelAnalysisRequest(BaseModel):
    reel_url: str = Field(..., description="Instagram reel URL to analyze")

class ReelAnalysisResponse(BaseModel):
    reel_url: str
    captions: List[str] = Field(..., description="6 unique captions (20-25 words each)")
    keywords: List[str] = Field(..., description="8 product-relevant keywords (1-3 words each)")
    hashtags: List[str] = Field(..., description="8 relevant hashtags")
    generated_at: str

class JobStatus(BaseModel):
    job_id: str
    status: str
    progress: Optional[str] = None
    results: Optional[List[Dict]] = None
    error: Optional[str] = None
    created_at: str
    completed_at: Optional[str] = None
    stats: Optional[Dict] = None

class JobResponse(BaseModel):
    job_id: str
    message: str
    status_url: str


# Utility functions
async def delay(seconds):
    """Helper function for delays"""
    await asyncio.sleep(seconds)

def calculate_relevance_score(profile_data, keyword):
    """Calculate relevance score (0-100) based on multiple factors"""
    score = 0 
    keyword_lower = keyword.lower()
    
    username = profile_data.get('username', '').lower()
    full_name = profile_data.get('full_name', '').lower()
    bio = profile_data.get('bio', '').lower()
    is_verified = profile_data.get('is_verified', False)
    follower_count = profile_data.get('follower_count', 0)
    
    # Exact username match (30 points)
    if keyword_lower == username:
        score += 30
    elif keyword_lower in username:
        score += 20
    elif username.startswith(keyword_lower):
        score += 15
    
    # Full name match (20 points)
    if keyword_lower in full_name:
        score += 20
    
    # Bio match (15 points)
    if bio and keyword_lower in bio:
        score += 15
    
    # Keyword words match (max 20)
    keyword_words = keyword_lower.split()
    word_match_score = 0
    for word in keyword_words:
        if len(word) >= 3:
            if word in username:
                word_match_score += 10
            elif word in full_name:
                word_match_score += 8
            elif word in bio:
                word_match_score += 5
    score += min(word_match_score, 20)
    
    # Verification bonus (10 points)
    if is_verified:
        score += 10
    
    # Follower count bonus (max 15 points)
    if follower_count > 1000000:
        score += 15
    elif follower_count > 100000:
        score += 10
    elif follower_count > 10000:
        score += 5
    elif follower_count > 1000:
        score += 3
    
    # Minimum score boost
    if score == 0:
        for word in keyword_words:
            if len(word) >= 3:
                if (word[:3] in username or word[:3] in full_name):
                    score += 5
    
    return min(score, 100)

async def analyze_reel_with_ai(reel_url: str, page=None) -> Dict:
    """
    Analyze Instagram reel using OpenAI GPT-4o-mini to generate:
    - 6 unique captions (20-25 words each)
    - 8 product-relevant keywords (1-3 words each)
    - 8 relevant hashtags
    """
    if not openai_client:
        raise HTTPException(
            status_code=500, 
            detail="OpenAI client not initialized. Please configure your API key."
        )
    
    logger.info(f"Analyzing reel with AI: {reel_url}")
    
    try:
        # Extract video context if page is available
        video_context = ""
        if page:
            try:
                await page.goto(reel_url, wait_until='domcontentloaded', timeout=20000)
                await delay(3)
                
                # Extract video caption/description
                video_context = await page.evaluate('''() => {
                    const elements = document.querySelectorAll('h1, span, div');
                    let caption = '';
                    for (let el of elements) {
                        const text = el.textContent;
                        if (text && text.length > 20 && text.length < 500) {
                            caption = text;
                            break;
                        }
                    }
                    return caption;
                }''')
                logger.info(f"Extracted video context: {video_context[:100]}...")
            except Exception as e:
                logger.warning(f"Could not extract video context: {str(e)}")
        
        # Prepare prompt for GPT-4o-mini
        prompt = f"""Analyze this Instagram Reel and generate marketing content.

Reel URL: {reel_url}
{f'Video Context: {video_context}' if video_context else ''}

Generate the following content based on the reel's theme, visuals, product usage, and context:

1. Generate exactly 6 unique captions for the reel
   - Each caption must contain exactly 20 to 25 words
   - Captions should be engaging and suitable for Instagram marketing
   - DO NOT use emojis, hashtags, or repeated phrases

2. Generate exactly 8 product-relevant keywords
   - Each keyword should be 1 to 3 words long
   - Keywords must clearly relate to the product shown in the video
   - Avoid generic or unrelated keywords

3. Generate exactly 8 relevant hashtags
   - Hashtags must be niche-specific and Instagram-optimized
   - DO NOT repeat product keywords as hashtags
   - Use lowercase hashtags without spaces
   - Format: #hashtagname (no capital letters)

CRITICAL: Return ONLY valid JSON in this exact format, with no explanations or extra text:
{{
    "captions": ["caption1", "caption2", "caption3", "caption4", "caption5", "caption6"],
    "keywords": ["keyword1", "keyword2", "keyword3", "keyword4", "keyword5", "keyword6", "keyword7", "keyword8"],
    "hashtags": ["#hashtag1", "#hashtag2", "#hashtag3", "#hashtag4", "#hashtag5", "#hashtag6", "#hashtag7", "#hashtag8"]
}}"""

        # Call OpenAI API with GPT-4o-mini
        response = await openai_client.chat.completions.create(
            model="gpt-4o-mini",  # Using GPT-4o-mini as specified
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert Instagram marketing content generator. You analyze reels and create engaging captions, relevant keywords, and optimized hashtags. Always return valid JSON with exactly the requested counts."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.8,
            max_tokens=800,
            response_format={"type": "json_object"}
        )
        
        # Parse response
        content = response.choices[0].message.content
        result = json.loads(content)
        
        # Validate response structure
        if not all(key in result for key in ['captions', 'keywords', 'hashtags']):
            raise ValueError("Invalid response structure from AI")
        
        if len(result['captions']) != 6:
            logger.warning(f"Expected 6 captions, got {len(result['captions'])}")
        if len(result['keywords']) != 8:
            logger.warning(f"Expected 8 keywords, got {len(result['keywords'])}")
        if len(result['hashtags']) != 8:
            logger.warning(f"Expected 8 hashtags, got {len(result['hashtags'])}")
        
        logger.info(f"✅ Successfully generated AI content for reel: {reel_url}")
        return {
            'reel_url': reel_url,
            'captions': result['captions'][:6],  # Ensure exactly 6
            'keywords': result['keywords'][:8],  # Ensure exactly 8
            'hashtags': result['hashtags'][:8],  # Ensure exactly 8
            'generated_at': datetime.now().isoformat()
        }
        
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse AI response as JSON: {str(e)}")
        raise HTTPException(status_code=500, detail=f"AI response parsing error: {str(e)}")
    except Exception as e:
        logger.error(f"Error in AI analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"AI analysis error: {str(e)}")

async def get_autosuggest_profiles(page, keyword, job_id):
    """Use Instagram's autosuggest API to get relevant profiles"""
    logger.info(f"[Job {job_id}] Fetching autosuggest profiles for: {keyword}")
    
    try:
        cookies = await page.context.cookies()
        csrf_token = next((c['value'] for c in cookies if c['name'] == 'csrftoken'), None)
        
        if not csrf_token:
            logger.warning(f"[Job {job_id}] No CSRF token found")
            return None
        
        api_response = await page.evaluate('''async (keyword, csrfToken) => {
            try {
                const response = await fetch(`https://www.instagram.com/api/v1/web/search/topsearch/?query=${encodeURIComponent(keyword)}`, {
                    method: 'GET',
                    headers: {
                        'x-csrftoken': csrfToken,
                        'x-ig-app-id': '936619743392459',
                        'x-requested-with': 'XMLHttpRequest'
                    },
                    credentials: 'include'
                });
                
                if (!response.ok) {
                    return null;
                }
                
                return await response.json();
            } catch (error) {
                console.error('API Error:', error);
                return null;
            }
        }''', keyword, csrf_token)
        
        if not api_response or 'users' not in api_response:
            logger.warning(f"[Job {job_id}] Autosuggest API returned no results")
            return None
        
        profiles = []
        for user_data in api_response.get('users', []):
            user = user_data.get('user', {})
            username = user.get('username', '')
            if username:
                profiles.append({
                    'username': username,
                    'full_name': user.get('full_name', ''),
                    'profile_pic_url': user.get('profile_pic_url', ''),
                    'is_verified': user.get('is_verified', False),
                    'follower_count': user.get('follower_count', 0),
                    'bio': '',
                    'url': f"https://www.instagram.com/{username}/"
                })
        
        logger.info(f"[Job {job_id}] Autosuggest returned {len(profiles)} profiles")
        return profiles
        
    except Exception as e:
        logger.error(f"[Job {job_id}] Error in autosuggest: {str(e)}")
        return None

async def login_to_instagram(page, username, password, job_id):
    """Login to Instagram with improved error handling"""
    logger.info(f"[Job {job_id}] 🔐 Logging in to Instagram as {username}")
    
    try:
        # Navigate to login page with extended timeout
        logger.info(f"[Job {job_id}] Navigating to Instagram login page...")
        await page.goto('https://www.instagram.com/accounts/login/', wait_until='networkidle', timeout=60000)
        await delay(5)  # Increased delay for page load
        
        logger.info(f"[Job {job_id}] Page loaded, current URL: {page.url}")
        
    except Exception as e:
        logger.warning(f"[Job {job_id}] Initial page load error: {str(e)}, continuing...")
        await delay(3)
    
    # Accept cookies with multiple attempts
    logger.info(f"[Job {job_id}] Attempting to accept cookies...")
    cookie_accepted = False
    cookie_buttons = [
        'button:has-text("Allow all cookies")',
        'button:has-text("Allow essential and optional cookies")',
        'button:has-text("Accept All")',
        'button:has-text("Accept")',
        'button:text("Only allow essential cookies")',
        '[role="button"]:has-text("Accept")'
    ]
    
    for button_selector in cookie_buttons:
        try:
            await page.click(button_selector, timeout=5000)
            logger.info(f"[Job {job_id}] ✅ Cookies accepted using: {button_selector}")
            cookie_accepted = True
            await delay(2)
            break
        except:
            continue
    
    if not cookie_accepted:
        logger.info(f"[Job {job_id}] No cookie banner found or already accepted")
    
    await delay(3)
    
    # Wait for and fill login form with multiple strategies
    logger.info(f"[Job {job_id}] Looking for login form...")
    
    try:
        # Strategy 1: Wait for username input with extended timeout
        try:
            await page.wait_for_selector('input[name="username"]', timeout=20000, state='visible')
            logger.info(f"[Job {job_id}] ✅ Login form found")
        except:
            # Strategy 2: Try alternative selectors
            alternative_selectors = [
                'input[aria-label="Phone number, username, or email"]',
                'input[type="text"]',
                'input[autocapitalize="off"]'
            ]
            
            form_found = False
            for selector in alternative_selectors:
                try:
                    await page.wait_for_selector(selector, timeout=10000, state='visible')
                    logger.info(f"[Job {job_id}] ✅ Login form found using: {selector}")
                    form_found = True
                    break
                except:
                    continue
            
            if not form_found:
                # Strategy 3: Take screenshot for debugging
                screenshot_path = f"login_error_{job_id}.png"
                await page.screenshot(path=screenshot_path)
                logger.error(f"[Job {job_id}] Screenshot saved to: {screenshot_path}")
                raise Exception('Login form not found after multiple attempts')
        
        # Fill username
        await page.fill('input[name="username"]', username)
        logger.info(f"[Job {job_id}] ✅ Username entered")
        await delay(1)
        
        # Fill password
        await page.fill('input[name="password"]', password)
        logger.info(f"[Job {job_id}] ✅ Password entered")
        await delay(2)
        
    except Exception as e:
        logger.error(f"[Job {job_id}] ❌ Error filling login form: {str(e)}")
        raise Exception(f'Error filling login form: {str(e)}')
    
    # Click login button
    logger.info(f"[Job {job_id}] Clicking login button...")
    try:
        # Try multiple button selectors
        login_buttons = [
            'button[type="submit"]',
            'button:has-text("Log in")',
            'button:has-text("Log In")',
            'div[role="button"]:has-text("Log in")'
        ]
        
        button_clicked = False
        for button_selector in login_buttons:
            try:
                await page.click(button_selector, timeout=5000)
                logger.info(f"[Job {job_id}] ✅ Login button clicked: {button_selector}")
                button_clicked = True
                break
            except:
                continue
        
        if not button_clicked:
            raise Exception("Could not find login button")
        
        await delay(8)  # Wait for login to process
        
    except Exception as e:
        logger.error(f"[Job {job_id}] ❌ Error clicking login button: {str(e)}")
        raise Exception(f'Error clicking login button: {str(e)}')
    
    # Verify login success
    logger.info(f"[Job {job_id}] Verifying login...")
    try:
        login_success = False
        selectors_to_try = [
            'svg[aria-label="Home"]',
            'a[href="/"]',
            'svg[aria-label="Search"]',
            'svg[aria-label="New post"]',
            'nav[role="navigation"]',
            '[aria-label="Home"]'
        ]
        
        for selector in selectors_to_try:
            try:
                await page.wait_for_selector(selector, timeout=8000)
                login_success = True
                logger.info(f"[Job {job_id}] ✅ Login successful - found: {selector}")
                break
            except:
                continue
        
        if not login_success:
            current_url = page.url
            logger.info(f"[Job {job_id}] Current URL after login: {current_url}")
            
            # Check if we're on a challenge page
            if 'challenge' in current_url:
                raise Exception('Login requires verification challenge - please verify your account manually')
            elif 'login' in current_url:
                raise Exception('Login failed - check credentials or account status')
            else:
                # We might be logged in even without finding selectors
                logger.info(f"[Job {job_id}] ⚠️ Login may have succeeded, proceeding...")
                await delay(5)
        
    except Exception as e:
        logger.error(f"[Job {job_id}] ❌ Login verification failed: {str(e)}")
        raise Exception(f'Login failed: {str(e)}')
    
    await delay(3)
    
    # Handle post-login popups
    logger.info(f"[Job {job_id}] Handling post-login popups...")
    
    # Dismiss "Save Your Login Info" popup
    try:
        save_info_buttons = [
            'button:has-text("Not now")',
            'button:has-text("Not Now")',
            'button:text("Not now")',
            '//button[contains(text(), "Not now")]'
        ]
        for button in save_info_buttons:
            try:
                await page.click(button, timeout=5000)
                logger.info(f"[Job {job_id}] ✅ Dismissed save login popup")
                await delay(2)
                break
            except:
                continue
    except Exception:
        logger.info(f"[Job {job_id}] No save login popup found")
    
    # Dismiss notifications popup
    try:
        notification_buttons = [
            'button:has-text("Not Now")',
            'button:has-text("Not now")',
            'button:text("Not Now")',
            '//button[contains(text(), "Not Now")]'
        ]
        for button in notification_buttons:
            try:
                await page.click(button, timeout=5000)
                logger.info(f"[Job {job_id}] ✅ Dismissed notifications popup")
                await delay(2)
                break
            except:
                continue
    except Exception:
        logger.info(f"[Job {job_id}] No notifications popup found")
    
    logger.info(f"[Job {job_id}] ✅ Login completed successfully!")
    await delay(2)

async def search_keyword(page, keyword, job_id):
    """Search for keyword on Instagram"""
    logger.info(f"[Job {job_id}] 🔍 Searching for keyword: {keyword}")
    
    try:
        # Try multiple selectors for search button
        search_clicked = False
        search_selectors = [
            'a[href="#"]:has(svg[aria-label="Search"])',
            'svg[aria-label="Search"]',
            '[aria-label="Search"]',
            'a[href*="search"]',
            'span:has-text("Search")'
        ]
        
        for selector in search_selectors:
            try:
                await page.click(selector, timeout=8000)
                search_clicked = True
                logger.info(f"[Job {job_id}] ✅ Search button clicked: {selector}")
                break
            except:
                continue 
        
        if not search_clicked:
            logger.error(f"[Job {job_id}] ❌ Could not find search button")
            return False
    except Exception as e:
        logger.error(f"[Job {job_id}] ❌ Search button error: {str(e)}")
        return False
    
    await delay(4)
    
    # Type in search box
    try:
        search_selectors = [
            'input[placeholder*="Search"]',
            'input[aria-label*="Search"]',
            'input[type="text"]',
            'input[placeholder*="search"]'
        ]
        
        search_input = None
        for selector in search_selectors:
            try:
                search_input = await page.wait_for_selector(selector, timeout=8000, state='visible')
                if search_input:
                    logger.info(f"[Job {job_id}] ✅ Search input found: {selector}")
                    break
            except:
                continue
        
        if not search_input:
            logger.error(f"[Job {job_id}] ❌ Could not find search input")
            return False
        
        await search_input.fill(keyword)
        logger.info(f"[Job {job_id}] ✅ Keyword typed: {keyword}")
        await delay(6)  # Wait for results to load
        
        # Verify results appeared
        try:
            await page.wait_for_selector('div[role="none"], div[role="dialog"], a[href*="/"]', timeout=10000)
            logger.info(f"[Job {job_id}] ✅ Search results loaded")
            return True
        except:
            logger.warning(f"[Job {job_id}] ⚠️ Search results may not have loaded, continuing...")
            return True
            
    except Exception as e:
        logger.error(f"[Job {job_id}] ❌ Search error: {str(e)}")
        return False

async def get_profile_links_with_scoring(page, keyword, min_score, job_id):
    """Extract profile links with scoring"""
    logger.info(f"[Job {job_id}] 📊 Extracting profiles from search results")
    await delay(4)
    
    profiles_data = await page.evaluate('''() => {
        const results = [];
        const seen = new Set();
        const allLinks = document.querySelectorAll('a[href*="/"]');
        
        allLinks.forEach(link => {
            const href = link.href;
            const match = href.match(/instagram\\.com\\/([^/?#]+)\\/?/);
            
            if (match && match[1] && 
                !href.includes('/explore/') && 
                !href.includes('/reels/') &&
                !href.includes('/reel/') &&
                !href.includes('/p/') &&
                !href.includes('/tv/') &&
                !match[1].startsWith('explore') &&
                match[1] !== 'accounts' &&
                match[1] !== 'direct') {
                
                const username = match[1];
                
                if (!seen.has(username)) {
                    seen.add(username);
                    
                    let fullName = '';
                    let container = link.closest('div');
                    
                    if (container) {
                        const spans = container.querySelectorAll('span');
                        for (let span of spans) {
                            const text = span.textContent.trim();
                            if (text && text !== username && !text.startsWith('@')) {
                                fullName = text;
                                break;
                            }
                        }
                    }
                    
                    results.push({
                        url: `https://www.instagram.com/${username}/`,
                        username: username,
                        full_name: fullName,
                        bio: ''
                    });
                }
            }
        });
        
        return results;
    }''')
    
    logger.info(f"[Job {job_id}] Found {len(profiles_data)} profiles in search")
    
    if len(profiles_data) == 0:
        logger.warning(f"[Job {job_id}] ⚠️ No profiles found, trying alternative method")
        await delay(3)
        
        profiles_data = await page.evaluate('''() => {
            const results = [];
            const seen = new Set();
            const elements = document.querySelectorAll('div, span, a');
            
            elements.forEach(el => {
                const text = el.textContent;
                const match = text.match(/@([a-zA-Z0-9._]+)/);
                if (match) {
                    const username = match[1];
                    if (!seen.has(username) && username.length > 2) {
                        seen.add(username);
                        results.push({
                            url: `https://www.instagram.com/${username}/`,
                            username: username,
                            full_name: '',
                            bio: ''
                        });
                    }
                }
            });
            
            return results;
        }''')
        
        logger.info(f"[Job {job_id}] Alternative method found {len(profiles_data)} profiles")
    
    scored_profiles = []
    
    for profile in profiles_data:
        score = calculate_relevance_score(profile, keyword)
        
        if score >= min_score:
            scored_profiles.append({
                'url': profile['url'],
                'username': profile['username'],
                'score': score
            })
            logger.info(f"[Job {job_id}] ✅ Profile @{profile['username']} scored {score}")
    
    scored_profiles.sort(key=lambda x: x['score'], reverse=True)
    
    # Auto-lower threshold if no results
    if len(scored_profiles) == 0 and len(profiles_data) > 0:
        logger.warning(f"[Job {job_id}] ⚠️ No profiles met score {min_score}, lowering to 20")
        for profile in profiles_data:
            score = calculate_relevance_score(profile, keyword)
            if score >= 20:
                scored_profiles.append({
                    'url': profile['url'],
                    'username': profile['username'],
                    'score': score
                })
        scored_profiles.sort(key=lambda x: x['score'], reverse=True)
    
    logger.info(f"[Job {job_id}] ✅ {len(scored_profiles)} profiles meet threshold")
    return [p['url'] for p in scored_profiles]

async def check_profile_is_public(page, profile_url, job_id):
    """Check if profile is public"""
    try:
        await page.goto(profile_url, wait_until='domcontentloaded', timeout=30000)
        await delay(4)
        
        # Check for private account message
        is_private = await page.locator('h2:has-text("This Account is Private")').count() > 0
        
        if not is_private:
            # Also check for alternative private messages
            private_text = await page.evaluate('''() => {
                const text = document.body.innerText.toLowerCase();
                return text.includes('this account is private') || text.includes('follow to see');
            }''')
            is_private = private_text
        
        logger.info(f"[Job {job_id}] Profile {profile_url} - Private: {is_private}")
        return not is_private
    except Exception as e:
        logger.error(f"[Job {job_id}] ❌ Error checking profile: {str(e)}")
        return False

async def scrape_reels_from_profile(page, profile_url, max_reels, job_id, generate_ai=False):
    """Scrape reels from a single public profile with optional AI content generation"""
    username = profile_url.split('/')[-2] if profile_url.endswith('/') else profile_url.split('/')[-1]
    logger.info(f"[Job {job_id}] 🎬 Scraping reels from @{username}")
    
    try:
        if page.url != profile_url:
            await page.goto(profile_url, wait_until='domcontentloaded', timeout=40000)
            await delay(4)
        
        # Double-check if private
        is_private = await page.locator('h2:has-text("This Account is Private")').count() > 0
        if is_private:
            logger.warning(f"[Job {job_id}] ⚠️ @{username} is private")
            return []
        
        # Try to click Reels tab
        try:
            reels_selectors = [
                'a[href*="/reels/"]',
                'a:has-text("Reels")',
                'svg[aria-label="Reels"]',
                '[aria-label="Reels"]'
            ]
            
            reels_clicked = False
            for selector in reels_selectors:
                try:
                    await page.click(selector, timeout=8000)
                    reels_clicked = True
                    logger.info(f"[Job {job_id}] ✅ Reels tab clicked for @{username}")
                    break
                except:
                    continue
            
            if not reels_clicked:
                logger.warning(f"[Job {job_id}] ⚠️ No Reels tab found for @{username}")
                return []
                
            await delay(5)
        except Exception as e:
            logger.warning(f"[Job {job_id}] ⚠️ No Reels section for @{username}")
            return []
        
        # Scroll to load more reels
        logger.info(f"[Job {job_id}] 📜 Scrolling to load reels for @{username}")
        previous_height = 0
        scroll_attempts = 0
        max_scroll_attempts = 5
        
        while scroll_attempts < max_scroll_attempts:
            await page.evaluate('window.scrollTo(0, document.body.scrollHeight)')
            await delay(3)
            
            current_height = await page.evaluate('document.body.scrollHeight')
            if current_height == previous_height:
                break
            previous_height = current_height
            scroll_attempts += 1
            logger.info(f"[Job {job_id}] Scroll {scroll_attempts}/{max_scroll_attempts}")
        
        # Extract reel URLs
        reel_urls = await page.evaluate(f'''(maxReels) => {{
            const links = Array.from(document.querySelectorAll('a[href*="/reel/"]'));
            const uniqueUrls = links
                .map(link => link.href)
                .filter((href, index, self) => self.indexOf(href) === index);
            return uniqueUrls.slice(0, maxReels);
        }}''', max_reels)
        
        logger.info(f"[Job {job_id}] ✅ Collected {len(reel_urls)} reels from @{username}")
        
        # Generate AI content if requested
        if generate_ai and len(reel_urls) > 0:
            if not openai_client:
                logger.warning(f"[Job {job_id}] ⚠️ AI generation skipped - OpenAI not configured")
                return reel_urls
            
            logger.info(f"[Job {job_id}] 🤖 Generating AI content for {len(reel_urls)} reels from @{username}")
            reels_with_ai = []
            
            for idx, reel_url in enumerate(reel_urls, 1):
                try:
                    logger.info(f"[Job {job_id}] AI analyzing reel {idx}/{len(reel_urls)}")
                    ai_content = await analyze_reel_with_ai(reel_url, page)
                    reels_with_ai.append(ai_content)
                    await delay(2)  # Rate limiting
                except Exception as e:
                    logger.error(f"[Job {job_id}] ❌ Failed AI for {reel_url}: {str(e)}")
                    # Still include the reel URL without AI content
                    reels_with_ai.append({
                        'reel_url': reel_url,
                        'error': str(e),
                        'captions': [],
                        'keywords': [],
                        'hashtags': []
                    })
            
            return reels_with_ai
        
        return reel_urls
        
    except Exception as error:
        logger.error(f"[Job {job_id}] ❌ Error scraping @{username}: {str(error)}")
        return []

async def run_scraper(job_id: str, config: ScraperConfig):
    """Main scraper function with improved error handling"""
    logger.info(f"[Job {job_id}] 🚀 Starting scraper job")
    
    try:
        jobs_storage[job_id]['status'] = 'running'
        jobs_storage[job_id]['progress'] = 'Initializing browser...'
        
        async with async_playwright() as p:
            logger.info(f"[Job {job_id}] 🌐 Launching browser (headless={config.headless})")
            browser = await p.chromium.launch(
                headless=config.headless,
                args=[
                    '--no-sandbox',
                    '--disable-setuid-sandbox',
                    '--disable-blink-features=AutomationControlled',
                    '--disable-dev-shm-usage',
                    '--disable-gpu'
                ],
                slow_mo=100  # Slow down operations by 100ms
            )
            
            context = await browser.new_context(
                viewport={'width': 1920, 'height': 1080},
                user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                locale='en-US',
                timezone_id='America/New_York',
                ignore_https_errors=True
            )
            
            # Set longer default timeout
            context.set_default_timeout(60000)
            
            page = await context.new_page()
            
            try:
                # Step 1: Login
                jobs_storage[job_id]['progress'] = 'Logging in to Instagram...'
                await login_to_instagram(page, config.username, config.password, job_id)
                await delay(4)
                
                # Step 2: Get profiles
                relevant_profiles = []
                
                if config.use_autosuggest:
                    jobs_storage[job_id]['progress'] = 'Fetching autosuggest profiles...'
                    autosuggest_results = await get_autosuggest_profiles(page, config.keyword, job_id)
                    
                    if autosuggest_results and len(autosuggest_results) > 0:
                        for profile in autosuggest_results:
                            score = calculate_relevance_score(profile, config.keyword)
                            if score >= config.min_relevance_score:
                                relevant_profiles.append(profile['url'])
                                logger.info(f"[Job {job_id}] ✅ Added @{profile['username']} from autosuggest (score: {score})")
                
                # Step 3: Regular search if needed
                if len(relevant_profiles) < config.max_profiles:
                    jobs_storage[job_id]['progress'] = 'Searching Instagram...'
                    search_success = await search_keyword(page, config.keyword, job_id)
                    
                    if search_success:
                        await delay(4)
                        search_profiles = await get_profile_links_with_scoring(
                            page, 
                            config.keyword, 
                            config.min_relevance_score,
                            job_id
                        )
                        
                        existing_urls = set(relevant_profiles)
                        for profile_url in search_profiles:
                            if profile_url not in existing_urls:
                                relevant_profiles.append(profile_url)
                                existing_urls.add(profile_url)
                
                if len(relevant_profiles) == 0:
                    logger.warning(f"[Job {job_id}] ⚠️ No relevant profiles found")
                    jobs_storage[job_id]['status'] = 'completed'
                    jobs_storage[job_id]['progress'] = 'No relevant profiles found'
                    jobs_storage[job_id]['results'] = []
                    jobs_storage[job_id]['completed_at'] = datetime.now().isoformat()
                    await browser.close()
                    return
                
                profiles_to_scrape = relevant_profiles[:config.max_profiles]
                logger.info(f"[Job {job_id}] ✅ Will scrape {len(profiles_to_scrape)} profiles")
                
                # Step 4: Scrape reels
                results = []
                skipped_private = 0
                
                for i, profile_url in enumerate(profiles_to_scrape, 1):
                    jobs_storage[job_id]['progress'] = f'Scraping profile {i}/{len(profiles_to_scrape)}...'
                    
                    match = re.search(r'instagram\.com/([^/?]+)', profile_url)
                    username_from_url = match.group(1) if match else 'unknown'
                    
                    # Check if public
                    is_public = await check_profile_is_public(page, profile_url, job_id)
                    
                    if not is_public:
                        logger.warning(f"[Job {job_id}] ⚠️ @{username_from_url} is private - skipping")
                        skipped_private += 1
                        continue
                    
                    # Scrape reels (with or without AI content)
                    reel_data = await scrape_reels_from_profile(
                        page, 
                        profile_url, 
                        config.max_reels_per_profile,
                        job_id,
                        config.generate_ai_content
                    )
                    
                    if len(reel_data) > 0:
                        if config.generate_ai_content:
                            results.append({
                                'profile': username_from_url,
                                'profileUrl': profile_url,
                                'reelCount': len(reel_data),
                                'reels': reel_data  # Contains AI-generated content
                            })
                        else:
                            results.append({
                                'profile': username_from_url,
                                'profileUrl': profile_url,
                                'reelCount': len(reel_data),
                                'reels': reel_data  # Just URLs
                            })
                        logger.info(f"[Job {job_id}] ✅ Successfully scraped {len(reel_data)} reels from @{username_from_url}")
                    
                    if i < len(profiles_to_scrape):
                        await delay(6)
                
                # Final results
                total_reels = sum(r['reelCount'] for r in results)
                logger.info(f"[Job {job_id}] ✅ Scraping completed - {len(results)} profiles, {total_reels} total reels")
                
                jobs_storage[job_id]['status'] = 'completed'
                jobs_storage[job_id]['progress'] = 'Scraping completed successfully'
                jobs_storage[job_id]['results'] = results
                jobs_storage[job_id]['completed_at'] = datetime.now().isoformat()
                jobs_storage[job_id]['stats'] = {
                    'keyword': config.keyword,
                    'relevant_profiles_found': len(relevant_profiles),
                    'public_profiles_scraped': len(results),
                    'private_profiles_skipped': skipped_private,
                    'total_reels_collected': total_reels,
                    'ai_content_generated': config.generate_ai_content
                }
                
            except Exception as error:
                logger.error(f"[Job {job_id}] ❌ Error during scraping: {str(error)}")
                jobs_storage[job_id]['status'] = 'failed'
                jobs_storage[job_id]['error'] = str(error)
                jobs_storage[job_id]['completed_at'] = datetime.now().isoformat()
            finally:
                await delay(3)
                await browser.close()
                logger.info(f"[Job {job_id}] 🔒 Browser closed")
                
    except Exception as e:
        logger.error(f"[Job {job_id}] ❌ Fatal error: {str(e)}")
        jobs_storage[job_id]['status'] = 'failed'
        jobs_storage[job_id]['error'] = str(e)
        jobs_storage[job_id]['completed_at'] = datetime.now().isoformat()


# ==================== API ENDPOINTS ====================

@app.get("/")
async def root():
    """Root endpoint with API documentation"""
    return {
        "message": "🎬 Instagram Reels Scraper API with AI Content Generator",
        "version": "2.0.0",
        "description": "Scrape Instagram reels by keyword with AI-based profile scoring and content generation",
        "status": "operational",
        "endpoints": {
            "POST /scrape": "Start a new scraping job",
            "POST /analyze-reel": "Analyze a single reel and generate AI content",
            "GET /status/{job_id}": "Check job status and results",
            "GET /jobs": "List all jobs",
            "DELETE /jobs/{job_id}": "Delete a job",
            "GET /health": "Health check"
        },
        "ai_features": {
            "model": "gpt-4o-mini",
            "enabled": openai_client is not None,
            "capabilities": [
                "Generate 6 unique captions (20-25 words each)",
                "Generate 8 product keywords (1-3 words each)",
                "Generate 8 relevant hashtags"
            ] if openai_client else ["AI features disabled - configure API key"]
        },
        "documentation": "/docs"
    }

@app.post("/scrape", response_model=JobResponse)
async def start_scraping(config: ScraperConfig, background_tasks: BackgroundTasks):
    """
    Start a new Instagram scraping job
    
    - **username**: Your Instagram username
    - **password**: Your Instagram password
    - **keyword**: Search keyword (e.g., "fitness", "food", "travel")
    - **max_profiles**: Maximum profiles to scrape (1-50)
    - **max_reels_per_profile**: Maximum reels per profile (1-100)
    - **min_relevance_score**: Minimum relevance score (0-100)
    - **use_autosuggest**: Use Instagram autosuggest API
    - **headless**: Run browser in headless mode
    - **generate_ai_content**: Generate AI captions, keywords, and hashtags
    """
    
    # Validate OpenAI API key if AI content generation is enabled
    if config.generate_ai_content:
        if not openai_client:
            raise HTTPException(
                status_code=400, 
                detail="OpenAI API key not configured. Please set OPENAI_API_KEY in the code to use AI content generation. Get your API key at: https://platform.openai.com/api-keys"
            )
    
    job_id = str(uuid.uuid4())
    
    jobs_storage[job_id] = {
        'job_id': job_id,
        'status': 'pending',
        'progress': 'Job created',
        'results': None,
        'error': None,
        'created_at': datetime.now().isoformat(),
        'completed_at': None,
        'config': config.dict()
    }
    
    logger.info(f"[Job {job_id}] 📝 Created new job for keyword: {config.keyword} (AI: {config.generate_ai_content})")
    background_tasks.add_task(run_scraper, job_id, config)
    
    return JobResponse(
        job_id=job_id,
        message="✅ Scraping job started successfully" + (" with AI content generation" if config.generate_ai_content else ""),
        status_url=f"/status/{job_id}"
    )

@app.post("/analyze-reel", response_model=ReelAnalysisResponse)
async def analyze_single_reel(request: ReelAnalysisRequest):
    """
    Analyze a single Instagram reel and generate AI-powered marketing content
    
    Returns:
    - 6 unique captions (20-25 words each)
    - 8 product-relevant keywords (1-3 words each)
    - 8 niche-specific hashtags
    
    Example:
    ```json
    {
        "reel_url": "https://www.instagram.com/reel/ABC123/"
    }
    ```
    """
    
    # Validate OpenAI API key
    if not openai_client:
        raise HTTPException(
            status_code=400, 
            detail="OpenAI API key not configured. Please set OPENAI_API_KEY in the code. Get your API key at: https://platform.openai.com/api-keys"
        )
    
    logger.info(f"🤖 Analyzing single reel: {request.reel_url}")
    
    try:
        # Analyze without browser context (faster for single reel)
        result = await analyze_reel_with_ai(request.reel_url, page=None)
        
        return ReelAnalysisResponse(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error analyzing reel: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to analyze reel: {str(e)}")

@app.get("/status/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str):
    """
    Get the status and results of a scraping job
    
    Returns job information including:
    - Current status (pending, running, completed, failed)
    - Progress message
    - Results (if completed)
    - Error details (if failed)
    - Statistics
    """
    if job_id not in jobs_storage:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    job = jobs_storage[job_id]
    
    return JobStatus(
        job_id=job['job_id'],
        status=job['status'],
        progress=job.get('progress'),
        results=job.get('results'),
        error=job.get('error'),
        created_at=job['created_at'],
        completed_at=job.get('completed_at'),
        stats=job.get('stats')
    )

@app.get("/jobs")
async def list_jobs():
    """
    List all scraping jobs with their current status
    
    Returns a summary of all jobs in the system
    """
    return {
        "total_jobs": len(jobs_storage),
        "jobs": [
            {
                "job_id": job_id,
                "status": job['status'],
                "progress": job.get('progress'),
                "keyword": job.get('config', {}).get('keyword'),
                "ai_enabled": job.get('config', {}).get('generate_ai_content', False),
                "created_at": job['created_at'],
                "completed_at": job.get('completed_at')
            }
            for job_id, job in jobs_storage.items()
        ]
    }

@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str):
    """
    Delete a job from storage
    
    Use this to clean up completed or failed jobs
    """
    if job_id not in jobs_storage:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    del jobs_storage[job_id]
    logger.info(f"🗑️ Job {job_id} deleted")
    return {"message": "✅ Job deleted successfully", "job_id": job_id}

@app.get("/health")
async def health_check():
    """
    Health check endpoint
    
    Returns API status and configuration details
    """
    
    # Check if OpenAI API key is configured
    openai_configured = openai_client is not None
    
    return {
        "status": "✅ healthy",
        "timestamp": datetime.now().isoformat(),
        "active_jobs": len([j for j in jobs_storage.values() if j['status'] == 'running']),
        "pending_jobs": len([j for j in jobs_storage.values() if j['status'] == 'pending']),
        "completed_jobs": len([j for j in jobs_storage.values() if j['status'] == 'completed']),
        "failed_jobs": len([j for j in jobs_storage.values() if j['status'] == 'failed']),
        "total_jobs": len(jobs_storage),
        "ai_features": {
            "enabled": openai_configured,
            "model": "gpt-4o-mini" if openai_configured else "not configured",
            "status": "✅ operational" if openai_configured else "⚠️ disabled - configure API key"
        }
    }


# ==================== STARTUP ====================

if __name__ == "__main__":
    import uvicorn
    
    print("=" * 70)
    print("🎬 Instagram Reels Scraper API with AI Content Generator")
    print("=" * 70)
    
    # Check OpenAI API key on startup
    if not openai_client:
        print("⚠️  WARNING: OpenAI API key not configured!")
        print("   AI content generation features will not work.")
        print("   Please set OPENAI_API_KEY at the top of this file.")
        print("   Get your API key at: https://platform.openai.com/api-keys")
        print("=" * 70)
    else:
        print("✅ OpenAI client configured - AI features enabled")
        print("   Model: gpt-4o-mini")
        print("=" * 70)
    
    print("\n📚 API Documentation: http://127.0.0.1:8000/docs")
    print("🏥 Health Check: http://127.0.0.1:8000/health")
    print("\n🚀 Starting server...\n")
    
    uvicorn.run(app, host="127.0.0.1", port=8000)