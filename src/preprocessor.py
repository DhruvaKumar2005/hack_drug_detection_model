import re
from typing import List, Dict

class DrugDetectionPreprocessor:
    def __init__(self):
        self.drug_keywords = [
            # Cannabis/Marijuana
            'weed', 'pot', 'marijuana', 'cannabis', 'grass', 'herb', 'mary jane', 
            'ganja', 'chronic', 'dope', 'bud', 'green', 'skunk', 'joint', 'blunt',
            'spliff', 'bowl', 'hit', 'toke', 'smoke', 'stash', 'nugs', 'kush', 
            'loud', 'fire', 'gas', 'thc', 'cbd',
            
            # Cocaine
            'cocaine', 'coke', 'blow', 'snow', 'powder', 'white', 'nose candy', 
            'charlie', 'crack', 'rock', 'base', 'freebase', 'hard', 'soft',
            
            # Heroin
            'heroin', 'smack', 'junk', 'horse', 'black tar', 'china white', 
            'brown sugar', 'cheese', 'dragon', 'gear', 'skag', 'mud',
            
            # Methamphetamine
            'meth', 'methamphetamine', 'crystal', 'ice', 'glass', 'crank', 
            'speed', 'chalk', 'blue', 'crystal meth', 'tina', 'shards',
            
            # MDMA/Ecstasy
            'ecstasy', 'mdma', 'molly', 'rolls', 'beans', 'pills', 'tabs', 'x', 'e',
            
            # LSD
            'lsd', 'acid', 'blotter', 'doses', 'lucy', 'trips', 'tabs',
            
            # Pills/Prescription
            'xanax', 'percocet', 'oxycontin', 'adderall', 'bars', 'benzos', 
            'opioids', 'painkillers', 'uppers', 'downers', 'percs', 'oxy', 'addies',
            
            # Synthetic drugs
            'spice', 'k2', 'bath salts', 'flakka', 'synthetic',
        ]
        
        self.transaction_keywords = [
            # Selling
            'selling', 'sell', 'for sale', 'available', 'got', 'have', 'supply',
            'dealer', 'plug', 'connect', 'distribution', 'wholesale', 'retail',
            'moving', 'pushing', 'dealing', 'trap', 'serve', 'front',
            
            # Buying
            'buying', 'buy', 'need', 'want', 'looking for', 'searching',
            'cop', 'score', 'pick up', 'grab', 'get', 'find', 'hook up',
            'link', 'source', 'connect me', 'who got', 'where to find'
        ]
    
    def clean_text(self, text: str) -> str:
        """Clean and preprocess text"""
        text = text.lower()
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        text = re.sub(r'[@#]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def extract_features(self, text: str) -> Dict:
        """Extract relevant features from text"""
        cleaned_text = self.clean_text(text)
        
        drug_matches = [word for word in self.drug_keywords if word in cleaned_text]
        transaction_matches = [word for word in self.transaction_keywords if word in cleaned_text]
        
        features = {
            'drug_keyword_count': len(drug_matches),
            'transaction_keyword_count': len(transaction_matches),
            'drug_keywords_found': drug_matches,
            'transaction_keywords_found': transaction_matches,
            'has_numbers': bool(re.search(r'\d', text)),
            'has_money_symbols': bool(re.search(r'[$€£¥₹]|\bdollar\b|\bmoney\b|\bcash\b', text)),
            'text_length': len(text),
            'word_count': len(text.split()),
            'contains_slang': any(word in cleaned_text for word in ['lit', 'fire', 'gas', 'loud', 'dank']),
            'urgency_indicators': bool(re.search(r'\bnow\b|\basap\b|\burgent\b|\bquick\b|\bfast\b', cleaned_text))
        }
        
        return features
