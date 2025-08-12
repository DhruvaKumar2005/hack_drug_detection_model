from transformers import pipeline
import torch
from typing import Dict, List
from .preprocessor import DrugDetectionPreprocessor

class DrugSubstanceDetector:
    def __init__(self):
        self.preprocessor = DrugDetectionPreprocessor()
        self.classifier = None
        self._load_model()
    
    def _load_model(self):
        """Load the pre-trained model"""
        print("Loading pre-trained model...")
        try:
            # Using a model trained on toxic content detection
            # This serves as a good base for substance abuse detection
            self.classifier = pipeline(
                "text-classification",
                model="martin-ha/toxic-comment-model",
                device=0 if torch.cuda.is_available() else -1
            )
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"⚠️  Primary model failed, loading fallback: {e}")
            # Fallback to general sentiment model
            self.classifier = pipeline(
                "text-classification",
                model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                device=0 if torch.cuda.is_available() else -1
            )
            print("✅ Fallback model loaded!")
    
    def _determine_risk_level(self, confidence: float, features: Dict) -> str:
        """Determine risk level based on confidence and features"""
        if confidence >= 0.8:
            return "🔴 High Risk"
        elif confidence >= 0.6:
            return "🟡 Medium Risk"
        elif confidence >= 0.4:
            return "🟠 Low Risk"
        else:
            return "🟢 Very Low Risk"
    
    def predict(self, text: str) -> Dict:
        """
        Predict if text contains drug/substance abuse related content
        
        Args:
            text (str): Input text to analyze
            
        Returns:
            Dict: Prediction results with confidence, features, and detected keywords
        """
        if not text.strip():
            raise ValueError("Input text cannot be empty")
        
        # Extract features using our custom preprocessing
        features = self.preprocessor.extract_features(text)
        
        # Get base prediction from transformer model
        try:
            result = self.classifier(text)
            # Handle different model outputs
            if isinstance(result, list):
                result = result[0]
            
            # Calculate base score
            if 'TOXIC' in result.get('label', '').upper():
                base_score = result['score']
            elif 'NEGATIVE' in result.get('label', '').upper():
                base_score = result['score'] * 0.7  # Scale down for sentiment models
            else:
                base_score = 1 - result['score'] if result['score'] > 0.5 else 0.3
                
        except Exception as e:
            print(f"Model prediction failed: {e}")
            base_score = 0.5  # Default neutral score
        
        # Enhanced scoring based on our keyword detection
        keyword_boost = 0
        
        # Drug keywords boost
        if features['drug_keyword_count'] > 0:
            keyword_boost += min(features['drug_keyword_count'] * 0.15, 0.4)
        
        # Transaction keywords boost
        if features['transaction_keyword_count'] > 0:
            keyword_boost += min(features['transaction_keyword_count'] * 0.1, 0.3)
        
        # Additional contextual boosts
        if features['has_money_symbols']:
            keyword_boost += 0.1
        if features['urgency_indicators']:
            keyword_boost += 0.1
        if features['contains_slang']:
            keyword_boost += 0.05
        
        # Final confidence calculation
        final_confidence = min(base_score + keyword_boost, 1.0)
        
        # Make final prediction
        prediction = "🚨 SUSPICIOUS" if final_confidence > 0.5 else "✅ NORMAL"
        risk_level = self._determine_risk_level(final_confidence, features)
        
        # Collect all detected keywords
        all_keywords = features['drug_keywords_found'] + features['transaction_keywords_found']
        
        return {
            'text': text,
            'prediction': prediction,
            'confidence': round(final_confidence, 4),
            'confidence_percentage': f"{final_confidence * 100:.1f}%",
            'risk_level': risk_level,
            'detected_keywords': all_keywords,
            'analysis': {
                'drug_terms_found': features['drug_keyword_count'],
                'transaction_terms_found': features['transaction_keyword_count'],
                'contains_numbers': features['has_numbers'],
                'contains_money_symbols': features['has_money_symbols'],
                'text_length': features['text_length'],
                'word_count': features['word_count'],
                'contains_slang': features['contains_slang'],
                'urgency_indicators': features['urgency_indicators']
            }
        }
    
    def batch_predict(self, texts: List[str]) -> List[Dict]:
        """Predict multiple texts at once"""
        results = []
        for i, text in enumerate(texts):
            print(f"Processing text {i+1}/{len(texts)}...")
            try:
                result = self.predict(text)
                results.append(result)
            except Exception as e:
                print(f"Error processing text {i+1}: {e}")
                results.append({
                    'text': text,
                    'error': str(e)
                })
        return results
