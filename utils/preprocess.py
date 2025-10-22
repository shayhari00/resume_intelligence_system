import nltk, re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download resources if not present
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    if not text:
        return ""
    # basic cleaning
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    tokens = [t for t in text.split() if t not in stop_words and len(t) > 1]
    stems = [ps.stem(t) for t in tokens]
    return ' '.join(stems)
