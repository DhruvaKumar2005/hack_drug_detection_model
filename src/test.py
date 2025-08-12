from .detector import DrugSubstanceDetector
import json

def print_result(result):
    """Pretty print the detection result"""
    print("\n" + "="*60)
    print(f"📝 TEXT: {result['text']}")
    print("="*60)
    print(f"🎯 PREDICTION: {result['prediction']}")
    print(f"📊 CONFIDENCE: {result['confidence_percentage']}")
    print(f"⚠️  RISK LEVEL: {result['risk_level']}")
    
    if result['detected_keywords']:
        print(f"🔍 DETECTED KEYWORDS: {', '.join(result['detected_keywords'])}")
    
    print("\n📈 DETAILED ANALYSIS:")
    analysis = result['analysis']
    print(f"   • Drug terms found: {analysis['drug_terms_found']}")
    print(f"   • Transaction terms found: {analysis['transaction_terms_found']}")
    print(f"   • Contains numbers: {'Yes' if analysis['contains_numbers'] else 'No'}")
    print(f"   • Contains money symbols: {'Yes' if analysis['contains_money_symbols'] else 'No'}")
    print(f"   • Word count: {analysis['word_count']}")
    print(f"   • Contains slang: {'Yes' if analysis['contains_slang'] else 'No'}")
    print(f"   • Urgency indicators: {'Yes' if analysis['urgency_indicators'] else 'No'}")

def test_sample_messages():
    """Test with predefined sample messages"""
    detector = DrugSubstanceDetector()
    
    sample_messages = [
        "Looking to buy some green stuff, anyone got good quality?",
        "Need to score some blow tonight, hit me up",
        "Hey, how are you doing today? Want to grab coffee?",
        "Got some fire kush for sale, dm me for prices",
        "Going to the pharmacy to pick up my prescription",
        "Anyone selling molly for the weekend party?",
        "The weather is really nice outside today",
        "Need some bars quick, got cash ready",
        "Wanna grab lunch tomorrow at that new place?",
        "Moving some product tonight, hit me up if interested"
    ]
    
    print("🧪 TESTING SAMPLE MESSAGES")
    print("="*60)
    
    suspicious_count = 0
    normal_count = 0
    
    for message in sample_messages:
        result = detector.predict(message)
        print_result(result)
        
        if "SUSPICIOUS" in result['prediction']:
            suspicious_count += 1
        else:
            normal_count += 1
    
    print("\n" + "="*60)
    print("📊 SUMMARY STATISTICS")
    print("="*60)
    print(f"Total messages tested: {len(sample_messages)}")
    print(f"🚨 Suspicious: {suspicious_count}")
    print(f"✅ Normal: {normal_count}")
    print(f"Suspicious rate: {(suspicious_count/len(sample_messages))*100:.1f}%")

def interactive_test():
    """Interactive testing mode"""
    detector = DrugSubstanceDetector()
    
    print("\n🎯 INTERACTIVE DRUG DETECTION TEST")
    print("="*60)
    print("Enter messages to test (type 'quit' to exit)")
    print("="*60)
    
    while True:
        try:
            text = input("\n💬 Enter message: ").strip()
            
            if text.lower() in ['quit', 'exit', 'q']:
                print("Goodbye! 👋")
                break
            
            if not text:
                print("❌ Please enter a message")
                continue
            
            result = detector.predict(text)
            print_result(result)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

def main():
    """Main function to run tests"""
    print("🔍 DRUG/SUBSTANCE ABUSE DETECTION MODEL")
    print("="*60)
    
    while True:
        print("\nChoose an option:")
        print("1. Test with sample messages")
        print("2. Interactive testing")
        print("3. Exit")
        
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == '1':
            test_sample_messages()
        elif choice == '2':
            interactive_test()
        elif choice == '3':
            print("Goodbye! 👋")
            break
        else:
            print("❌ Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()
