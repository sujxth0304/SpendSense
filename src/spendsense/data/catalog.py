"""Merchant & category catalog for the synthetic transaction generator.

Each category defines:
  * brands  — national merchants with the raw *aliases* banks actually print
              (legal entity names, abbreviations, gateway descriptors). Several
              aliases are deliberately shared across categories (RELIANCE RETAIL,
              JUBILANT FOODWORKS, REBEL FOODS, TRENT LTD …) to create real ambiguity.
  * locals  — word parts used to procedurally mint long-tail local merchants
              (kirana stores, dhabas, clinics …) so the vocabulary is open-ended
              and many test-set merchants are never seen in training.
  * amount, channel and hour-of-day profiles, so tabular features carry signal.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Brand:
    name: str
    aliases: tuple[str, ...]
    popularity: float = 1.0
    price_points: tuple[float, ...] | None = None  # fixed fares / plan prices
    amount_scale: float = 1.0


@dataclass(frozen=True)
class CategorySpec:
    name: str
    share: float  # share of *one-off* (non-recurring) transactions
    median: float  # median amount in INR
    sigma: float  # lognormal sigma
    channels: dict[str, float]
    hours: tuple[tuple[float, float, float], ...]  # (centre, sd, weight) mixture
    brands: tuple[Brand, ...]
    local_prefixes: tuple[str, ...] = ()
    local_cores: tuple[str, ...] = ()
    local_share: float = 0.0  # P(txn goes to a local merchant)
    weekend_boost: float = 1.0
    round_to: int | None = None  # round amounts (cash, fuel, rent)
    price_points: tuple[float, ...] | None = None
    extra: dict = field(default_factory=dict)


def B(name: str, *aliases: str, pop: float = 1.0, pp=None, scale: float = 1.0) -> Brand:
    return Brand(name, aliases or (name.upper(),), pop, tuple(pp) if pp else None, scale)


LOCAL_PREFIX_COMMON = (
    "SHREE", "SRI", "NEW", "JAI", "OM", "SAI", "BALAJI", "LAXMI", "GANESH", "ROYAL",
    "KRISHNA", "MAHALAXMI", "DURGA", "STAR", "CITY", "GOLDEN", "SUPREME", "MODERN",
)

CATEGORY_SPECS: dict[str, CategorySpec] = {
    "groceries": CategorySpec(
        "groceries", 0.15, 700, 0.8,
        {"UPI": 0.6, "POS": 0.3, "CARD_ONLINE": 0.1},
        ((10.5, 2.0, 0.4), (19.0, 2.0, 0.6)),
        (
            B("DMart", "DMART", "AVENUE SUPERMARTS", "D MART", "DMART READY", pop=3),
            B("BigBasket", "BIGBASKET", "BIG BASKET", "INNOVATIVE RETAIL CONCEPTS", "BB NOW", pop=2.5),
            B("Blinkit", "BLINKIT", "GROFERS INDIA", "BLINK COMMERCE", pop=2.5),
            B("Zepto", "ZEPTO", "KIRANAKART TECHNOLOGIES", "ZEPTO MARKETPLACE", pop=2.5),
            B("Swiggy Instamart", "SWIGGY INSTAMART", "INSTAMART", "SWIGGY IM", pop=2),
            B("Reliance Fresh", "RELIANCE FRESH", "RELIANCE SMART", "RELIANCE RETAIL", pop=1.5),
            B("JioMart", "JIOMART", "RELIANCE RETAIL", "JIO MART"),
            B("More", "MORE RETAIL", "MORE SUPERMARKET", "MORE MEGASTORE"),
            B("Spencer's", "SPENCERS RETAIL", "SPENCERS"),
            B("Nature's Basket", "NATURES BASKET", "GODREJ NATURES BASKET", pop=0.5),
            B("Amazon Fresh", "AMAZON FRESH", "AMZN FRESH", pop=0.8),
            B("Star Bazaar", "STAR BAZAAR", "TRENT HYPERMARKET", pop=0.6),
            B("Country Delight", "COUNTRY DELIGHT", "SVA FARMS", pop=0.6),
        ),
        LOCAL_PREFIX_COMMON + ("FRESH", "ANNAPURNA", "GREEN"),
        ("KIRANA", "GENERAL STORES", "PROVISION STORE", "SUPERMARKET", "MART", "TRADERS",
         "DAIRY", "VEGETABLES", "FRUITS", "MILK CENTRE", "DEPARTMENTAL STORE"),
        local_share=0.35,
    ),
    "dining": CategorySpec(
        "dining", 0.08, 450, 0.75,
        {"UPI": 0.5, "POS": 0.5},
        ((13.0, 1.5, 0.4), (20.5, 1.5, 0.5), (9.0, 1.0, 0.1)),
        (
            B("McDonald's", "MCDONALDS", "HARDCASTLE RESTAURANTS", "MC DONALDS", "CONNAUGHT PLAZA REST", pop=2),
            B("Starbucks", "STARBUCKS", "TATA STARBUCKS", pop=1.5),
            B("Cafe Coffee Day", "CAFE COFFEE DAY", "CCD", "COFFEE DAY GLOBAL"),
            B("KFC", "KFC", "DEVYANI INTERNATIONAL", "SAPPHIRE FOODS", pop=1.5),
            B("Burger King", "BURGER KING", "RESTAURANT BRANDS ASIA"),
            B("Pizza Hut", "PIZZA HUT", "DEVYANI INTERNATIONAL", "SAPPHIRE FOODS"),
            B("Haldiram's", "HALDIRAMS", "HALDIRAM SNACKS", "HALDIRAM FOODS"),
            B("Barbeque Nation", "BARBEQUE NATION", "BARBEQUE NATION HOSP", pop=0.7, scale=3),
            B("Chaayos", "CHAAYOS", "SUNSHINE TEAHOUSE", pop=0.8, scale=0.5),
            B("Third Wave Coffee", "THIRD WAVE COFFEE", "THIRD WAVE COFFEE ROASTERS", pop=0.7),
            B("Social", "SOCIAL", "IMPRESARIO HANDMADE", pop=0.6, scale=2.5),
            B("Domino's", "DOMINOS PIZZA", "JUBILANT FOODWORKS", pop=0.6),
            B("Chai Point", "CHAI POINT", "MOUNTAIN TRAIL FOODS", pop=0.7, scale=0.3),
        ),
        ("HOTEL", "CAFE", "NEW", "PUNJABI", "UDUPI", "ANNAPOORNA", "SAGAR", "ROYAL", "SPICE",
         "BIRYANI", "PARADISE", "MEGHANA", "A2B", "SANGEETHA", "BOMBAY"),
        ("RESTAURANT", "DHABA", "BHAVAN", "CAFE", "KITCHEN", "BAR AND GRILL", "FAMILY RESTAURANT",
         "BAKERY", "SWEETS", "TIFFINS", "FOOD COURT", "MESS", "DARSHINI"),
        local_share=0.45, weekend_boost=1.6,
    ),
    "food_delivery": CategorySpec(
        "food_delivery", 0.09, 380, 0.5,
        {"UPI": 0.6, "CARD_ONLINE": 0.4},
        ((13.0, 1.0, 0.35), (21.0, 1.5, 0.55), (23.5, 0.8, 0.10)),
        (
            B("Swiggy", "SWIGGY", "BUNDL TECHNOLOGIES", "SWIGGY LIMITED", "SWIGGY ORDER", pop=4),
            B("Zomato", "ZOMATO", "ZOMATO LTD", "ZOMATO MEDIA", "ETERNAL LTD", pop=4),
            B("Domino's", "DOMINOS", "JUBILANT FOODWORKS", "DOMINOS PIZZA", pop=1.2),
            B("EatSure", "EATSURE", "REBEL FOODS", pop=0.6),
            B("Faasos", "FAASOS", "REBEL FOODS", pop=0.5),
            B("Box8", "BOX8", "EUPHORIA FOODS", pop=0.4),
            B("Magicpin", "MAGICPIN", "SAMAST TECHNOLOGIES", pop=0.4),
            B("Pizza Hut Delivery", "PIZZAHUT DELIVERY", "SAPPHIRE FOODS", pop=0.4),
        ),
        weekend_boost=1.3,
    ),
    "transport": CategorySpec(
        "transport", 0.09, 180, 0.8,
        {"UPI": 0.55, "CARD_ONLINE": 0.25, "POS": 0.1, "AUTOPAY": 0.1},
        ((9.0, 1.5, 0.4), (19.0, 2.0, 0.5), (23.0, 1.5, 0.1)),
        (
            B("Uber", "UBER", "UBER INDIA", "UBER BV", "UBER RIDES", pop=3),
            B("Ola", "OLA", "ANI TECHNOLOGIES", "OLACABS", "OLA CABS", pop=2.5),
            B("Rapido", "RAPIDO", "ROPPEN TRANSPORTATION", pop=2, scale=0.4),
            B("Namma Yatri", "NAMMA YATRI", "MOVING TECH", pop=0.7, scale=0.6),
            B("Delhi Metro", "DMRC", "DELHI METRO RAIL", "DMRC SMART CARD", pop=1, pp=(10, 20, 30, 40, 50, 60)),
            B("Mumbai Metro", "MMOPL", "MUMBAI METRO ONE", pop=0.7, pp=(10, 20, 30, 40)),
            B("Namma Metro", "BMRCL", "BANGALORE METRO", pop=0.8, pp=(10, 20, 30, 40, 50, 60)),
            B("FASTag", "FASTAG", "NETC FASTAG", "IHMCL", "FASTAG RECHARGE", pop=1.5, scale=2.5),
            B("BluSmart", "BLUSMART", "BLUSMART MOBILITY", pop=0.5),
            B("Mumbai Local", "MUMBAI SUBURBAN", "UTS MOBILE", "CR UTS", pop=0.6, pp=(5, 10, 15, 20)),
        ),
        LOCAL_PREFIX_COMMON,
        ("TAXI SERVICE", "AUTO STAND", "PARKING", "CAB SERVICE", "TRAVELS", "MOTORS", "AUTO RICKSHAW"),
        local_share=0.15,
    ),
    "fuel": CategorySpec(
        "fuel", 0.05, 1200, 0.6,
        {"POS": 0.55, "UPI": 0.45},
        ((10.0, 3.0, 0.6), (18.0, 2.0, 0.4)),
        (
            B("Indian Oil", "INDIAN OIL", "IOCL", "INDIANOIL", "IOC FUEL", pop=3),
            B("HPCL", "HPCL", "HP PETROL PUMP", "HINDUSTAN PETROLEUM", pop=2.5),
            B("BPCL", "BPCL", "BHARAT PETROLEUM", "BHARATPETROLEUM", "BPCL SMARTFLEET", pop=2.5),
            B("Shell", "SHELL INDIA", "SHELL", "SHELL INDIA MARKETS", pop=0.8),
            B("Nayara", "NAYARA ENERGY", "ESSAR OIL", pop=0.8),
            B("Jio-bp", "JIO BP", "RELIANCE BP MOBILITY", "RELIANCE BP", pop=0.8),
        ),
        LOCAL_PREFIX_COMMON + ("HIGHWAY",),
        ("FILLING STATION", "PETROLEUM", "SERVICE STATION", "FUELS", "AUTO FUELS", "FUEL POINT"),
        local_share=0.4, round_to=50,
    ),
    "shopping_online": CategorySpec(
        "shopping_online", 0.09, 1100, 1.0,
        {"CARD_ONLINE": 0.5, "UPI": 0.5},
        ((14.0, 4.0, 0.5), (22.0, 2.0, 0.5)),
        (
            B("Amazon", "AMAZON", "AMAZON PAY", "AMAZON SELLER SERVICES", "AMZN MKTP IN", "AMAZON IN", pop=5),
            B("Flipkart", "FLIPKART", "FLIPKART INTERNET", "FKRT", "FLIPKART PAYMENTS", pop=4),
            B("Myntra", "MYNTRA", "MYNTRA DESIGNS", pop=2),
            B("Ajio", "AJIO", "RELIANCE AJIO", "RELIANCE RETAIL", pop=1.2),
            B("Meesho", "MEESHO", "FASHNEAR TECHNOLOGIES", pop=1.5, scale=0.5),
            B("Nykaa", "NYKAA", "FSN ECOMMERCE", "NYKAA FASHION", pop=1.2),
            B("Tata Cliq", "TATA CLIQ", "TATA UNISTORE", pop=0.6),
            B("Snapdeal", "SNAPDEAL", "ACEVECTOR", pop=0.4),
            B("Lenskart", "LENSKART", "LENSKART SOLUTIONS", pop=0.5, scale=2),
            B("FirstCry", "FIRSTCRY", "BRAINBEES SOLUTIONS", pop=0.5),
            B("Croma Online", "CROMA ONLINE", "INFINITI RETAIL", pop=0.4, scale=4),
            B("Decathlon Online", "DECATHLON ONLINE", "DECATHLON SPORTS INDIA", pop=0.4),
        ),
        weekend_boost=1.2,
    ),
    "shopping_retail": CategorySpec(
        "shopping_retail", 0.06, 1800, 1.0,
        {"POS": 0.65, "UPI": 0.35},
        ((13.0, 2.0, 0.3), (18.5, 2.0, 0.7)),
        (
            B("Zudio", "ZUDIO", "TRENT LTD", pop=2, scale=0.5),
            B("Westside", "WESTSIDE", "TRENT LTD", pop=1.5),
            B("Lifestyle", "LIFESTYLE", "LIFESTYLE INTERNATIONAL", pop=1.2),
            B("Shoppers Stop", "SHOPPERS STOP", "SHOPPERSSTOP", pop=1),
            B("Pantaloons", "PANTALOONS", "ABFRL", "ADITYA BIRLA FASHION", pop=1.2),
            B("Max Fashion", "MAX FASHION", "LANDMARK GROUP", "MAX RETAIL", pop=1.2),
            B("Reliance Trends", "RELIANCE TRENDS", "RELIANCE RETAIL", pop=1.2),
            B("Decathlon", "DECATHLON", "DECATHLON SPORTS INDIA", pop=1),
            B("Croma", "CROMA", "INFINITI RETAIL", pop=0.8, scale=4),
            B("Reliance Digital", "RELIANCE DIGITAL", "RELIANCE RETAIL", pop=0.8, scale=4),
            B("IKEA", "IKEA", "IKEA INDIA", pop=0.5, scale=2),
            B("H&M", "H&M", "H AND M HENNES", "HENNES MAURITZ", pop=0.8),
            B("Bata", "BATA", "BATA INDIA", pop=0.8),
            B("Tanishq", "TANISHQ", "TITAN COMPANY", pop=0.3, scale=10),
        ),
        LOCAL_PREFIX_COMMON + ("FASHION", "TRENDY"),
        ("GARMENTS", "FOOTWEAR", "ELECTRONICS", "MOBILES", "COLLECTION", "TEXTILES", "JEWELLERS",
         "OPTICALS", "HARDWARE", "GIFT CENTRE", "STATIONERY", "BOUTIQUE", "SAREES"),
        local_share=0.4, weekend_boost=1.7,
    ),
    "utilities": CategorySpec(
        "utilities", 0.01, 1400, 0.6,
        {"NETBANKING": 0.35, "UPI": 0.45, "AUTOPAY": 0.2},
        ((11.0, 3.0, 0.7), (20.0, 2.0, 0.3)),
        (
            B("BESCOM", "BESCOM", "BANGALORE ELECTRICITY", pop=1.5),
            B("Tata Power", "TATA POWER", "TATA POWER DDL", "TPDDL", pop=1.5),
            B("Adani Electricity", "ADANI ELECTRICITY", "AEML", "ADANI ELEC MUMBAI", pop=1.2),
            B("MSEDCL", "MSEDCL", "MAHAVITARAN", "MAHARASHTRA STATE ELEC", pop=1.5),
            B("BSES", "BSES RAJDHANI", "BSES YAMUNA", "BRPL", pop=1.2),
            B("TANGEDCO", "TANGEDCO", "TNEB", "TAMIL NADU GENERATION", pop=1.2),
            B("Mahanagar Gas", "MAHANAGAR GAS", "MGL", pop=0.8, scale=0.5),
            B("Indraprastha Gas", "INDRAPRASTHA GAS", "IGL", pop=0.8, scale=0.5),
            B("BWSSB", "BWSSB", "BANGALORE WATER SUPPLY", pop=0.6, scale=0.4),
            B("Indane", "INDANE GAS", "INDANE", "IOCL LPG", pop=1, pp=(803, 853, 903)),
            B("HP Gas", "HP GAS", "HPCL LPG", pop=0.8, pp=(803, 853, 905)),
            B("Bharat Gas", "BHARAT GAS", "BPCL LPG", pop=0.8, pp=(803, 855, 903)),
        ),
    ),
    "telecom": CategorySpec(
        "telecom", 0.01, 450, 0.5,
        {"UPI": 0.55, "AUTOPAY": 0.2, "NETBANKING": 0.1, "CARD_ONLINE": 0.15},
        ((12.0, 4.0, 1.0),),
        (
            B("Jio", "RELIANCE JIO", "JIO PREPAID", "JIO", "RJIL", pop=4),
            B("Airtel", "AIRTEL", "BHARTI AIRTEL", "AIRTEL PREPAID", "AIRTEL POSTPAID", pop=3.5),
            B("Vi", "VODAFONE IDEA", "VI PREPAID", "VODAIDEA", "VIL", pop=1.5),
            B("BSNL", "BSNL", "BHARAT SANCHAR NIGAM", pop=0.5),
            B("ACT Fibernet", "ACT FIBERNET", "ATRIA CONVERGENCE", pop=0.8, scale=1.6),
            B("JioFiber", "JIOFIBER", "JIO FIBER", "RELIANCE JIO INFOCOMM", pop=1, scale=1.6),
            B("Airtel Xstream", "AIRTEL XSTREAM", "AIRTEL BROADBAND", pop=0.8, scale=1.6),
            B("Hathway", "HATHWAY", "HATHWAY CABLE", pop=0.4, scale=1.4),
        ),
        price_points=(199, 239, 299, 349, 399, 479, 599, 666, 719, 799, 999, 1199),
    ),
    "subscriptions": CategorySpec(
        "subscriptions", 0.005, 299, 0.6,
        {"AUTOPAY": 0.4, "CARD_ONLINE": 0.5, "UPI": 0.1},
        ((3.0, 1.5, 0.5), (12.0, 4.0, 0.5)),
        (
            B("Netflix", "NETFLIX", "NETFLIX COM", "NETFLIX.COM", "NETFLIX ENTERTAINMENT", pop=3, pp=(149, 199, 499, 649)),
            B("Spotify", "SPOTIFY", "SPOTIFY INDIA", "SPOTIFY AB", "SPOTIFY P", pop=2.5, pp=(119, 149, 179, 229)),
            B("Amazon Prime", "AMAZON PRIME", "PRIME VIDEO", "AMZN PRIME", pop=2, pp=(299, 599, 1499)),
            B("Disney+ Hotstar", "HOTSTAR", "DISNEY HOTSTAR", "NOVI DIGITAL", "JIOHOTSTAR", pop=2, pp=(149, 299, 499)),
            B("YouTube Premium", "GOOGLE YOUTUBE", "YOUTUBE PREMIUM", "GOOGLE YOUTUBEPREMIUM", pop=1.5, pp=(129, 149, 189)),
            B("Apple", "APPLE.COM/BILL", "APPLE SERVICES", "ITUNES.COM", "APPLE MEDIA SERVICES", pop=1.2, pp=(99, 149, 199, 749)),
            B("Google One", "GOOGLE ONE", "GOOGLE STORAGE", "GOOGLE PLAY ONE", pop=1, pp=(130, 210, 650)),
            B("Microsoft 365", "MICROSOFT 365", "MSFT STORE", "MICROSOFT INDIA", pop=0.6, pp=(489, 619)),
            B("SonyLIV", "SONYLIV", "CULVER MAX", pop=0.5, pp=(299, 399)),
            B("Zee5", "ZEE5", "ZEE ENTERTAINMENT", pop=0.5, pp=(99, 149, 199)),
            B("Cult.fit", "CULTFIT", "CURE FIT", "CULT FIT HEALTHCARE", pop=0.8, pp=(999, 1499, 1950, 2499)),
            B("Audible", "AUDIBLE", "AUDIBLE INDIA", pop=0.3, pp=(199,)),
            B("LinkedIn Premium", "LINKEDIN", "LINKEDIN PREMIUM", "LINKEDIN SINGAPORE", pop=0.4, pp=(1567, 2399)),
            B("ChatGPT", "OPENAI", "CHATGPT SUBSCRIPTION", "OPENAI LLC", pop=0.8, pp=(399, 1999)),
            B("Swiggy One", "SWIGGY ONE", "BUNDL SWIGGY ONE", pop=0.5, pp=(99, 149)),
            B("Zomato Gold", "ZOMATO GOLD", "ZOMATO MEMBERSHIP", pop=0.4, pp=(99, 149)),
            B("Tata Play", "TATA PLAY", "TATA SKY", pop=0.6, pp=(249, 399, 549)),
        ),
    ),
    "entertainment": CategorySpec(
        "entertainment", 0.035, 600, 0.8,
        {"CARD_ONLINE": 0.45, "UPI": 0.4, "POS": 0.15},
        ((15.0, 3.0, 0.4), (20.0, 2.0, 0.6)),
        (
            B("BookMyShow", "BOOKMYSHOW", "BIGTREE ENTERTAINMENT", "BMS", "BOOK MY SHOW", pop=3),
            B("PVR INOX", "PVR", "PVR INOX", "PVR LTD", "INOX LEISURE", pop=2.5),
            B("Paytm Insider", "INSIDER", "PAYTM INSIDER", pop=0.8),
            B("District", "DISTRICT", "DISTRICT BY ZOMATO", pop=0.8),
            B("Steam", "STEAM", "STEAMGAMES", "VALVE CORP", pop=0.6),
            B("PlayStation", "PLAYSTATION NETWORK", "SONY PSN", "PLAYSTATION STORE", pop=0.5),
            B("Dream11", "DREAM11", "SPORTA TECHNOLOGIES", pop=1, scale=0.4),
            B("Wonderla", "WONDERLA", "WONDERLA HOLIDAYS", pop=0.3, scale=3),
            B("Timezone", "TIMEZONE", "TIMEZONE ENTERTAINMENT", pop=0.5),
            B("Smaaash", "SMAAASH", "SMAAASH ENTERTAINMENT", pop=0.3),
        ),
        ("FUN", "ROYAL", "STAR", "GALAXY", "SKY", "URBAN", "PLAY", "NEON"),
        ("GAMING ZONE", "BOWLING", "CLUB", "LOUNGE", "CINEMAS", "ARCADE", "SNOOKER", "KARAOKE"),
        local_share=0.2, weekend_boost=1.8,
    ),
    "travel": CategorySpec(
        "travel", 0.03, 4500, 1.0,
        {"CARD_ONLINE": 0.6, "UPI": 0.35, "POS": 0.05},
        ((11.0, 4.0, 0.6), (21.0, 2.0, 0.4)),
        (
            B("MakeMyTrip", "MAKEMYTRIP", "MMT", "MAKE MY TRIP", pop=3),
            B("Goibibo", "GOIBIBO", "IBIBO GROUP", pop=1.5),
            B("IRCTC", "IRCTC", "IRCTC ETICKETING", "INDIAN RAILWAY", "IRCTC WEB", pop=3, scale=0.4),
            B("IndiGo", "INDIGO", "INTERGLOBE AVIATION", "6E INDIGO", pop=2.5, scale=1.5),
            B("Air India", "AIR INDIA", "AIRINDIA", "AIR INDIA LTD", pop=1.5, scale=1.6),
            B("Akasa Air", "AKASA AIR", "SNV AVIATION", pop=0.6, scale=1.4),
            B("Cleartrip", "CLEARTRIP", "CLEARTRIP PVT", pop=0.8),
            B("EaseMyTrip", "EASEMYTRIP", "EASY TRIP PLANNERS", pop=0.6),
            B("OYO", "OYO", "ORAVEL STAYS", "OYO ROOMS", pop=1.2, scale=0.6),
            B("Airbnb", "AIRBNB", "AIRBNB PAYMENTS", pop=0.6, scale=1.5),
            B("Booking.com", "BOOKING.COM", "BOOKING COM BV", pop=0.5, scale=1.5),
            B("redBus", "REDBUS", "IBIBO REDBUS", "REDBUS IN", pop=1.2, scale=0.3),
            B("Taj Hotels", "TAJ HOTELS", "IHCL", "INDIAN HOTELS CO", pop=0.3, scale=3),
        ),
        LOCAL_PREFIX_COMMON + ("HOLIDAY", "PARADISE"),
        ("TOURS AND TRAVELS", "HOLIDAYS", "RESIDENCY", "LODGE", "HOTEL AND RESORT", "GUEST HOUSE",
         "INN", "HOMESTAY"),
        local_share=0.2, weekend_boost=1.3,
    ),
    "health": CategorySpec(
        "health", 0.035, 650, 1.0,
        {"UPI": 0.55, "POS": 0.3, "CARD_ONLINE": 0.15},
        ((11.0, 2.5, 0.5), (19.0, 2.0, 0.5)),
        (
            B("Apollo Pharmacy", "APOLLO PHARMACY", "APOLLO HEALTHCO", "APOLLO 247", pop=2.5),
            B("Apollo Hospitals", "APOLLO HOSPITALS", "APOLLO HOSPITALS ENT", pop=0.8, scale=4),
            B("MedPlus", "MEDPLUS", "OPTIVAL HEALTH", "MEDPLUS MART", pop=2),
            B("PharmEasy", "PHARMEASY", "AXELIA SOLUTIONS", pop=1.2),
            B("Tata 1mg", "TATA 1MG", "1MG TECHNOLOGIES", "TATA1MG", pop=1.2),
            B("Netmeds", "NETMEDS", "NETMEDS MARKETPLACE", pop=0.8),
            B("Practo", "PRACTO", "PRACTO TECHNOLOGIES", pop=0.6),
            B("Fortis", "FORTIS HEALTHCARE", "FORTIS HOSPITAL", pop=0.5, scale=5),
            B("Manipal Hospitals", "MANIPAL HOSPITALS", "MANIPAL HEALTH", pop=0.5, scale=5),
            B("Dr Lal PathLabs", "DR LAL PATHLABS", "LAL PATHLABS", pop=0.6, scale=1.5),
            B("Thyrocare", "THYROCARE", "THYROCARE TECHNOLOGIES", pop=0.4),
            B("Wellness Forever", "WELLNESS FOREVER", "WELLNESS FOREVER MEDI", pop=0.6),
        ),
        LOCAL_PREFIX_COMMON + ("LIFE", "CARE", "SANJIVANI", "DHANVANTARI"),
        ("MEDICALS", "PHARMACY", "CLINIC", "DIAGNOSTICS", "HOSPITAL", "DENTAL CARE", "CHEMIST",
         "MEDICAL STORE", "NURSING HOME", "EYE CARE", "PATH LAB"),
        local_share=0.5,
    ),
    "education": CategorySpec(
        "education", 0.012, 3500, 1.2,
        {"NETBANKING": 0.4, "UPI": 0.4, "CARD_ONLINE": 0.2},
        ((11.0, 3.0, 0.7), (20.0, 2.0, 0.3)),
        (
            B("BYJU'S", "BYJUS", "THINK AND LEARN", pop=1.2),
            B("Unacademy", "UNACADEMY", "SORTING HAT TECH", pop=1),
            B("Coursera", "COURSERA", "COURSERA INC", pop=0.8),
            B("Udemy", "UDEMY", "UDEMY INC", pop=1, scale=0.2),
            B("upGrad", "UPGRAD", "UPGRAD EDUCATION", pop=0.6, scale=5),
            B("Vedantu", "VEDANTU", "VEDANTU INNOVATIONS", pop=0.6),
            B("Physics Wallah", "PHYSICSWALLAH", "PHYSICS WALLAH", "PW LIVE", pop=1, scale=0.5),
            B("Simplilearn", "SIMPLILEARN", "SIMPLILEARN SOLUTIONS", pop=0.4, scale=3),
            B("Scaler", "SCALER", "INTERVIEWBIT", "INTERVIEWBIT SOFTWARE", pop=0.3, scale=5),
        ),
        ("ST XAVIERS", "DPS", "KENDRIYA VIDYALAYA", "SRI CHAITANYA", "NARAYANA", "GREENWOOD",
         "NEW HORIZON", "RYAN", "VIBGYOR", "ALLEN", "AAKASH", "FIITJEE", "PODAR", "ORCHIDS"),
        ("SCHOOL", "PUBLIC SCHOOL", "ACADEMY", "COACHING CENTRE", "INSTITUTE", "COLLEGE",
         "INTERNATIONAL SCHOOL", "CLASSES", "TUTORIALS"),
        local_share=0.5,
    ),
    "rent_housing": CategorySpec(
        "rent_housing", 0.004, 18000, 0.45,
        {"NEFT_IMPS": 0.5, "UPI": 0.4, "NETBANKING": 0.1},
        ((10.0, 3.0, 1.0),),
        (
            B("NoBroker", "NOBROKER", "NOBROKER RENT", "NOBROKER TECHNOLOGIES", pop=1.5),
            B("CRED RentPay", "CRED RENT", "CRED RENTPAY", "DREAMPLUG RENT", pop=1.5),
            B("Housing.com", "HOUSING COM RENT", "LOCON SOLUTIONS", pop=0.6),
            B("MyGate", "MYGATE", "VIVISH TECHNOLOGIES", pop=1, scale=0.15),
            B("NoBrokerHood", "NOBROKERHOOD", "NOBROKER HOOD", pop=0.6, scale=0.15),
        ),
        ("GREEN VALLEY", "SUNSHINE", "PRESTIGE", "LODHA", "SOBHA", "ROYAL PALMS", "SHANTI NAGAR",
         "BRIGADE", "GODREJ", "MAHAVIR", "SAI KRUPA", "SIDDHIVINAYAK"),
        ("CHS", "APARTMENT OWNERS ASSN", "SOCIETY MAINTENANCE", "RESIDENTS WELFARE", "HOUSING SOCIETY",
         "APARTMENTS"),
        local_share=0.3, round_to=500,
    ),
    "insurance": CategorySpec(
        "insurance", 0.004, 2500, 0.9,
        {"AUTOPAY": 0.45, "NETBANKING": 0.25, "UPI": 0.2, "CARD_ONLINE": 0.1},
        ((4.0, 2.0, 0.4), (13.0, 3.0, 0.6)),
        (
            B("LIC", "LIC OF INDIA", "LIFE INSURANCE CORP", "LICI", "LIC PREMIUM", pop=3),
            B("HDFC Life", "HDFC LIFE", "HDFC STANDARD LIFE", pop=1.5),
            B("ICICI Prudential", "ICICI PRU LIFE", "ICICIPRULIFE", "ICICI PRUDENTIAL", pop=1.5),
            B("SBI Life", "SBI LIFE", "SBI LIFE INSURANCE", pop=1.2),
            B("Star Health", "STAR HEALTH", "STAR HEALTH AND ALLIED", pop=1.2),
            B("Niva Bupa", "NIVA BUPA", "MAX BUPA", pop=0.8),
            B("Tata AIG", "TATA AIG", "TATA AIG GENERAL", pop=0.8),
            B("Bajaj Allianz", "BAJAJ ALLIANZ", "BAJAJ GENERAL", pop=0.8),
            B("Acko", "ACKO GENERAL", "ACKO", pop=0.8),
            B("Digit", "GO DIGIT", "DIGIT INSURANCE", pop=0.6),
            B("PolicyBazaar", "POLICYBAZAAR", "PB FINTECH", pop=0.8),
        ),
    ),
    "transfers": CategorySpec(
        "transfers", 0.10, 1500, 1.2,
        {"UPI": 0.75, "NEFT_IMPS": 0.25},
        ((12.0, 4.0, 0.6), (21.0, 2.0, 0.4)),
        (),  # P2P — narration names a person; see PERSON_* below
        weekend_boost=1.2,
    ),
    "cash_withdrawal": CategorySpec(
        "cash_withdrawal", 0.04, 3000, 0.7,
        {"ATM": 1.0},
        ((11.0, 3.0, 0.5), (19.0, 2.0, 0.5)),
        (),
        round_to=500,
    ),
}

# --- people (P2P transfers, landlords) ---------------------------------------------------
PERSON_FIRST = (
    "RAHUL", "PRIYA", "AMIT", "SNEHA", "VIKRAM", "ANJALI", "ROHAN", "POOJA", "ARJUN", "NEHA",
    "KARTHIK", "DIVYA", "SURESH", "LAKSHMI", "MANOJ", "KAVYA", "ADITYA", "MEERA", "SANJAY", "ISHA",
    "VIVEK", "SWATI", "RAJESH", "ANITA", "DEEPAK", "SHRUTI", "NIKHIL", "RITU", "ABHISHEK", "TANVI",
    "MOHAMMED", "FATIMA", "JOSEPH", "MARY", "GURPREET", "HARPREET", "VENKATESH", "SUDHA", "PRAKASH",
    "GEETHA", "ARUN", "REKHA", "SURYA", "BHAVANA", "RAMESH", "SUNITA", "KIRAN", "ASHA", "VARUN", "NAINA",
)
PERSON_LAST = (
    "SHARMA", "VERMA", "PATEL", "IYER", "REDDY", "NAIR", "SINGH", "GUPTA", "KUMAR", "RAO",
    "MENON", "JOSHI", "DESAI", "MEHTA", "PILLAI", "KHAN", "CHOPRA", "BANERJEE", "DAS", "MUKHERJEE",
    "AGARWAL", "SHETTY", "KULKARNI", "PANDEY", "MISHRA", "YADAV", "CHAUHAN", "GOWDA", "NAIDU", "SHAH",
)

# --- payment rails -----------------------------------------------------------------------
BANKS = ("HDFC", "ICIC", "SBIN", "UTIB", "KKBK", "YESB", "PUNB", "BARB", "IDFB", "INDB", "CNRB")
VPA_HANDLES = ("okaxis", "okhdfcbank", "okicici", "oksbi", "ybl", "paytm", "ibl", "axl", "apl")
UPI_NOTES = ("Payment", "PAY", "UPI", "NA", "paid via app", "Collect", "sent", "order", "")
P2P_NOTES = ("sent", "NA", "UPI", "pay", "dinner", "split", "trip", "gift", "thanks", "", "", "")
RENT_NOTES = ("rent", "RENT", "house rent", "rent month", "NA", "", "")

# Payment aggregators that frequently *hide* the real merchant behind their own descriptor.
AGGREGATORS = ("PAYTM", "PHONEPE", "GOOGLE PAY", "AMAZON PAY", "RAZORPAY", "PAYU", "BILLDESK",
               "CCAVENUE", "CRED", "MOBIKWIK", "CASHFREE", "JUSPAY")
# Categories commonly paid through bill-pay aggregators get hidden more often.
AGGREGATOR_RATE = {
    "utilities": 0.30, "telecom": 0.30, "insurance": 0.15, "education": 0.12,
    "entertainment": 0.08, "travel": 0.08,
}
AGGREGATOR_RATE_DEFAULT = 0.05

CITIES = ("MUMBAI", "BENGALURU", "DELHI", "HYDERABAD", "CHENNAI", "PUNE", "KOLKATA",
          "AHMEDABAD", "GURGAON", "NOIDA", "KOCHI", "JAIPUR", "LUCKNOW", "INDORE", "CHANDIGARH")
CITY_ALIASES = {
    "MUMBAI": ("MUMBAI", "BOMBAY", "MUM", "ANDHERI", "THANE", "NAVI MUMBAI"),
    "BENGALURU": ("BENGALURU", "BANGALORE", "BLR", "KORAMANGALA", "WHITEFIELD", "BANGALORE IN"),
    "DELHI": ("DELHI", "NEW DELHI", "DEL", "DWARKA", "SAKET"),
    "HYDERABAD": ("HYDERABAD", "HYD", "SECUNDERABAD", "GACHIBOWLI"),
    "CHENNAI": ("CHENNAI", "MADRAS", "CHN", "T NAGAR", "ADYAR"),
    "PUNE": ("PUNE", "PUN", "HINJEWADI", "KOTHRUD"),
    "KOLKATA": ("KOLKATA", "CALCUTTA", "KOL", "SALT LAKE"),
    "AHMEDABAD": ("AHMEDABAD", "AMD", "AHMEDABAD IN"),
    "GURGAON": ("GURGAON", "GURUGRAM", "GGN"),
    "NOIDA": ("NOIDA", "GREATER NOIDA"),
    "KOCHI": ("KOCHI", "COCHIN", "ERNAKULAM"),
    "JAIPUR": ("JAIPUR", "JPR"),
    "LUCKNOW": ("LUCKNOW", "LKO"),
    "INDORE": ("INDORE", "IDR"),
    "CHANDIGARH": ("CHANDIGARH", "CHD", "MOHALI"),
}

CHANNELS = ("UPI", "POS", "CARD_ONLINE", "NETBANKING", "AUTOPAY", "NEFT_IMPS", "ATM")
