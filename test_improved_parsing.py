#!/usr/bin/env python3
"""
Test script for improved text report analyzer functionality
Tests the enhanced parsing for stadium, spin friendly, and seam friendly fields
"""

import re
import sys
import os

# Add the current directory to Python path to import from app2
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the functions from app2.py
try:
    from app2 import extract_features_from_text, analyze_pitch_report, extract_stadium_fallback
except ImportError:
    print("Error: Could not import functions from app2.py")
    print("Make sure app2.py is in the same directory")
    sys.exit(1)

def test_stadium_parsing():
    """Test stadium name extraction with various formats"""
    print("=" * 60)
    print("TESTING STADIUM PARSING")
    print("=" * 60)
    
    test_cases = [
        "Playing at Eden Gardens for the T20 match",
        "The match is at Wankhede Stadium",
        "Venue is Melbourne Cricket Ground",
        "Ground is MCG",
        "Playing at Lord's",
        "Match at The Oval",
        "Stadium is Trent Bridge",
        "Playing at Headingley",
        "Venue is Old Trafford",
        "Ground is The Gabba",
        "Playing at Adelaide Oval",
        "Match at Newlands in Cape Town",
        "Stadium is Wanderers in Johannesburg",
        "Playing at Kingsmead in Durban",
        "Venue is Centurion",
        "Ground is M. Chinnaswamy Stadium in Bangalore",
        "Playing at M. A. Chidambaram Stadium in Chennai",
        "Match at Arun Jaitley Stadium in Delhi",
        "Stadium is Holkar Stadium in Indore",
        "Playing at Rajiv Gandhi International Stadium in Hyderabad"
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\nTest {i}: {test_case}")
        result = extract_features_from_text(test_case)
        if 'stadium' in result:
            print(f"  ✅ Stadium: {result['stadium']}")
        else:
            print(f"  ❌ Stadium: NOT FOUND")
            # Try fallback
            fallback = extract_stadium_fallback(test_case)
            if fallback:
                print(f"  🔄 Fallback: {fallback}")

def test_spin_seam_friendly():
    """Test spin and seam friendly detection"""
    print("\n" + "=" * 60)
    print("TESTING SPIN/SEAM FRIENDLY DETECTION")
    print("=" * 60)
    
    test_cases = [
        # Spin friendly positive cases
        "The pitch is spin friendly and will help spinners",
        "This is a spinning pitch with good turn",
        "Spinners will be effective on this track",
        "The surface offers good assistance for spin bowling",
        "Pitch will turn and favor spinners",
        "Turning track that will help spin bowlers",
        "Spinners will thrive on this surface",
        "Spin bowling will be key to success",
        
        # Spin friendly negative cases
        "The pitch is not spin friendly",
        "No spin assistance on this track",
        "Anti-spin conditions today",
        "Bad for spin bowling",
        "Spin won't work on this surface",
        "Not conducive to spin bowling",
        "Poor conditions for spinners",
        "Limited spin assistance available",
        
        # Seam friendly positive cases
        "The pitch is seam friendly with good movement",
        "This is a seaming pitch",
        "Seamers will be effective early on",
        "Good seam movement expected",
        "Pace bowling will work well",
        "Seamers will thrive on this surface",
        "Early movement for fast bowlers",
        "New ball movement expected",
        
        # Seam friendly negative cases
        "The pitch is not seam friendly",
        "No seam movement on this track",
        "Anti-seam conditions",
        "Bad for seam bowling",
        "Seam won't work on this surface",
        "Not conducive to seam bowling",
        "Poor conditions for seamers",
        "Limited seam assistance",
        
        # Mixed cases
        "Spin friendly but not seam friendly",
        "Seam friendly early, then spin takes over",
        "Neither spin nor seam friendly",
        "Both spin and seam will work"
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\nTest {i}: {test_case}")
        result = extract_features_from_text(test_case)
        
        spin_result = result.get('spin_friendly', 'NOT FOUND')
        seam_result = result.get('seam_friendly', 'NOT FOUND')
        
        print(f"  Spin Friendly: {spin_result}")
        print(f"  Seam Friendly: {seam_result}")

def test_comprehensive_parsing():
    """Test comprehensive parsing with complex text reports"""
    print("\n" + "=" * 60)
    print("TESTING COMPREHENSIVE PARSING")
    print("=" * 60)
    
    test_reports = [
        {
            "text": "Playing at Eden Gardens for a T20 match. The pitch looks dry with minimal grass cover. Weather is sunny with temperature around 30°C and humidity at 70%. The surface appears to be spin-friendly with good bounce. Spinners will be effective on this track.",
            "expected": {
                "stadium": "Eden Gardens",
                "match_format": "T20",
                "pitch_type": "Dry",
                "weather": "Sunny",
                "temperature": 30.0,
                "humidity": 70.0,
                "spin_friendly": "True",
                "bounce": 3.5  # fallback
            }
        },
        {
            "text": "Test match at Wankhede Stadium. The pitch is green with about 20% grass cover. Weather is overcast, temperature 25°C. The surface looks hard and should provide good bounce. Seamers will be effective early on with good movement.",
            "expected": {
                "stadium": "Wankhede Stadium",
                "match_format": "Test",
                "pitch_type": "Green",
                "weather": "Overcast",
                "temperature": 25.0,
                "grass_cover": 20.0,
                "seam_friendly": "True",
                "bounce": 3.5  # fallback
            }
        },
        {
            "text": "ODI at MCG. The pitch is flat and dry with no grass. Weather is clear, temperature 22°C. Low bounce expected, typical score around 280. The track will be slow and low, favoring spinners. Not seam friendly.",
            "expected": {
                "stadium": "MCG",
                "match_format": "ODI",
                "pitch_type": "Flat",
                "weather": "Sunny",
                "temperature": 22.0,
                "spin_friendly": "True",
                "seam_friendly": "False",
                "avg_runs": 280.0
            }
        },
        {
            "text": "The pitch at Lord's looks hard with good grass cover. Weather is cloudy, temperature 18°C. This is a seam-friendly track with excellent bounce. Fast bowlers will enjoy these conditions.",
            "expected": {
                "stadium": "Lord's",
                "weather": "Cloudy",
                "temperature": 18.0,
                "pitch_type": "Hard",
                "seam_friendly": "True",
                "bounce": 3.5  # fallback
            }
        }
    ]
    
    for i, test_case in enumerate(test_reports, 1):
        print(f"\nTest Report {i}:")
        print(f"Text: {test_case['text']}")
        
        # Test basic extraction
        basic_result = extract_features_from_text(test_case['text'])
        print(f"\nBasic Extraction:")
        for key, value in basic_result.items():
            print(f"  {key}: {value}")
        
        # Test comprehensive analysis
        analysis_result, confidence = analyze_pitch_report(test_case['text'])
        print(f"\nComprehensive Analysis:")
        for key, value in analysis_result.items():
            conf = confidence.get(key, 0)
            print(f"  {key}: {value} (confidence: {conf:.1%})")
        
        # Check expected results
        print(f"\nExpected vs Actual:")
        for key, expected_value in test_case['expected'].items():
            actual_value = analysis_result.get(key, 'NOT FOUND')
            status = "✅" if str(actual_value) == str(expected_value) else "❌"
            print(f"  {status} {key}: Expected {expected_value}, Got {actual_value}")

def test_edge_cases():
    """Test edge cases and error handling"""
    print("\n" + "=" * 60)
    print("TESTING EDGE CASES")
    print("=" * 60)
    
    edge_cases = [
        "",  # Empty string
        "Short",  # Too short
        "Temperature 100°C humidity 150% bounce 15",  # Invalid ranges
        "Playing at Unknown Stadium",  # Unknown stadium
        "The pitch is neither spin nor seam friendly",  # Neither
        "Weather is very hot and humid",  # Descriptive without numbers
        "Match at a random venue name",  # Random venue
    ]
    
    for i, test_case in enumerate(edge_cases, 1):
        print(f"\nEdge Case {i}: '{test_case}'")
        try:
            result, confidence = analyze_pitch_report(test_case)
            print(f"  Result: {result}")
            print(f"  Confidence: {confidence}")
        except Exception as e:
            print(f"  Error: {e}")

def main():
    """Run all tests"""
    print("CRICKET PITCH TEXT REPORT ANALYZER - IMPROVED PARSING TESTS")
    print("=" * 80)
    
    try:
        test_stadium_parsing()
        test_spin_seam_friendly()
        test_comprehensive_parsing()
        test_edge_cases()
        
        print("\n" + "=" * 80)
        print("ALL TESTS COMPLETED")
        print("=" * 80)
        
    except Exception as e:
        print(f"\nError during testing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
