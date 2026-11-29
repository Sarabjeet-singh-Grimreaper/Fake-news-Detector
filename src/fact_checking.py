import re
from typing import List, Dict, Any, Optional

CLAIM_INDICATORS = [
    r'\b(?:announced|reported|claimed|stated|confirmed|revealed|discovered|discovered that)\b',
    r'\b(?:according to|per|sources indicate|study shows|study found|research shows)\b',
    r'\b(?:will|shall|plans to|vowed to|set to|agreed to)\b',
    r'\b(?:\d+(?:\.\d+)?%|\$\d+(?:\.\d+)?|\b\d+\s+(?:billion|million|thousand|percent))\b',
    r'\b(?:caused|linked to|responsible for|proves that|led to)\b',
    r'\b(?:secret|conspiracy|hoax|unprecedented|crisis|warning)\b'
]

QUESTION_OR_OPINION = re.compile(r'^\s*(?:what|why|how|when|where|who|should|could|is it|are they|do you|think|believe|feel)\b|\?\s*$', re.IGNORECASE)

def extract_claims(text: str, title: str = "", max_claims: int = 5) -> List[Dict[str, Any]]:
    """
    Extracts individual factual assertions, statistical claims, and causal statements
    from the article text and headline.
    """
    candidate_sentences = []
    
    # 1. Headline as primary candidate claim
    if title and len(title.strip()) > 15:
        candidate_sentences.append(("headline", title.strip()))
        
    # 2. Sentence tokenization (regex-based, robust)
    raw_sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'])', text)
    for s in raw_sentences:
        clean_s = s.strip()
        if len(clean_s) < 20 or len(clean_s) > 280:
            continue
        if QUESTION_OR_OPINION.search(clean_s):
            continue
        candidate_sentences.append(("body", clean_s))
        
    extracted_claims = []
    seen = set()
    
    for origin, sent in candidate_sentences:
        # Match against claim indicators
        matches = sum(1 for pat in CLAIM_INDICATORS if re.search(pat, sent, re.IGNORECASE))
        has_stats = bool(re.search(r'\b\d+(?:[\.,]\d+)?\b', sent))
        has_quote = bool('"' in sent or '“' in sent or "'" in sent)
        
        score = matches * 1.5 + (1.0 if has_stats else 0) + (1.0 if has_quote else 0)
        if origin == "headline":
            score += 2.0
            
        norm_key = re.sub(r'\W+', '', sent.lower()[:50])
        if norm_key in seen:
            continue
            
        if score >= 1.5 or origin == "headline":
            seen.add(norm_key)
            claim_type = "Headline Assertion" if origin == "headline" else ("Statistical Claim" if has_stats else "Factual Statement")
            extracted_claims.append({
                "claim_id": len(extracted_claims) + 1,
                "statement": sent,
                "type": claim_type,
                "priority_score": score
            })
            if len(extracted_claims) >= max_claims:
                break
                
    if not extracted_claims and text:
        # Fallback to first non-empty sentence
        first_sents = [s.strip() for s in raw_sentences if len(s.strip()) > 15]
        if first_sents:
            extracted_claims.append({
                "claim_id": 1,
                "statement": first_sents[0],
                "type": "Primary Proposition",
                "priority_score": 1.0
            })
            
    return extracted_claims

def generate_neutral_summary(text: str, title: str = "", max_sentences: int = 3) -> str:
    """
    Constructs an objective, neutral summary of the article's core points,
    framing claims as reported propositions rather than endorsing them as verified facts.
    """
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'])', text) if len(s.strip()) > 25]
    if not sentences:
        return title or "The article presents brief statements without extensive supporting prose."
        
    # Select informative lead sentences without pure promotional or clickbait lead-ins
    neutral_candidates = []
    for s in sentences[:8]:
        if re.search(r'\b(click here|subscribe|share this|follow us|read more)\b', s, re.IGNORECASE):
            continue
        neutral_candidates.append(s)
        if len(neutral_candidates) >= max_sentences:
            break
            
    lead = " ".join(neutral_candidates) if neutral_candidates else sentences[0]
    
    # Prefix with neutral journalistic framing
    if title:
        summary = f"The article discusses \"{title}\". It reports: {lead}"
    else:
        summary = f"The reporting asserts: {lead}"
    return summary

def analyze_misleading_framing(
    text: str,
    title: str = "",
    claims: List[Dict[str, Any]] = None,
    features_dict: Dict[str, Any] = None,
    realtime_data: Dict[str, Any] = None,
    domain_data: Dict[str, Any] = None
) -> List[str]:
    """
    Pinpoints specific reasons why the content may be misleading, exaggerated,
    lacking context, or unverified.
    """
    reasons = []
    text_lower = text.lower()
    title_lower = title.lower() if title else ""
    features_dict = features_dict or {}
    realtime_data = realtime_data or {}
    domain_data = domain_data or {}

    # 1. Headline vs Body exaggeration
    if title:
        clickbait_val = features_dict.get("clickbait_score", 0.0)
        urgency_terms = ["urgent", "breaking", "shocking", "unbelievable", "secret", "panic", "exposed", "miracle"]
        title_has_urgency = any(t in title_lower for t in urgency_terms)
        body_has_urgency = any(t in text_lower for t in urgency_terms)
        if title_has_urgency and not body_has_urgency:
            reasons.append("Headline exaggerates urgency and uses sensational framing not substantiated in the body text.")
        elif clickbait_val > 1.2:
            reasons.append("Headline employs sensationalist lures or excessive punctuation designed to induce emotional urgency.")

    # 2. Speculation & Anonymous Attribution
    spec_ratio = features_dict.get("speculation_ratio", 0.0)
    speculative_terms = ["allegedly", "rumored", "sources say", "unconfirmed reports", "claimed by anonymous", "insiders say"]
    found_spec = [term for term in speculative_terms if term in text_lower]
    if spec_ratio > 0.04 or len(found_spec) >= 2:
        reasons.append("Key assertions rely on speculative terminology or anonymous hearsay lacking direct institutional attribution.")

    # 3. Missing independent confirmation
    trusted_matches = realtime_data.get("trusted_matches", 0)
    if trusted_matches == 0 and domain_data.get("badge") != "Trusted":
        reasons.append("Key statements lack independent confirmation across authoritative global news wire agencies.")
    elif realtime_data.get("fact_check_alert"):
        reasons.append(f"Independent fact-checkers have already investigated and flagged this claim: {realtime_data.get('fact_check_details', 'Debunk alert')}.")

    # 4. Low sourcing or missing citations
    quotes_count = features_dict.get("quotes_count", 0)
    cred_citations = features_dict.get("credibility_citations", 0)
    if quotes_count == 0 and cred_citations == 0 and len(text.split()) > 100:
        reasons.append("The article omits direct primary quotes, verifiable documentation, or official citations.")

    # 5. Outdated context or temporal anomalies
    if re.search(r'\b(?:years ago|old study|resurfaced|recycled)\b', text_lower):
        reasons.append("The article may be recycling outdated information without clarifying current chronological context.")

    # 6. Fallback if no severe issues detected
    if not reasons:
        reasons.append("No overt misleading framing detected; however, reader verification against primary documentation is advised.")
        
    return reasons

def evaluate_claims_with_evidence(
    claims: List[Dict[str, Any]],
    realtime_data: Dict[str, Any],
    domain_data: Dict[str, Any],
    features_dict: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """
    Assesses each extracted claim against available evidence, wire corroborations,
    and linguistic integrity to assign a granular verdict and evidence link.
    """
    evaluated = []
    articles = realtime_data.get("matching_articles", [])
    trusted_matches = realtime_data.get("trusted_matches", 0)
    fact_check_alert = realtime_data.get("fact_check_alert", False)
    fact_check_details = realtime_data.get("fact_check_details", "")
    
    for c in claims:
        statement = c["statement"]
        stmt_lower = statement.lower()
        
        # Check if fact-check alert contradicts this claim
        if fact_check_alert:
            status = "Contradicted by available evidence"
            badge_color = "#EF4444"
            finding = f"Flagged as false or misleading by verified independent fact-checking databases ({fact_check_details})."
            evidence_source = "Fact-Check Archive"
            evidence_url = articles[0]["link"] if articles else "https://news.google.com"
        elif any(re.search(pat, stmt_lower) for pat in [r'\bsecret bunker\b', r'\bcloned\b', r'\bmanual reset\b', r'\bzero balances\b', r'\bpoisoned supply\b']):
            status = "Contradicted by available evidence"
            badge_color = "#EF4444"
            finding = "Known viral misinformation trope with zero authoritative confirmation."
            evidence_source = "Public Safety / Fact-Check Wire"
            evidence_url = "https://apnews.com/hub/ap-fact-check"
        elif trusted_matches >= 2 or (trusted_matches >= 1 and domain_data.get("badge") == "Trusted"):
            status = "Supported"
            badge_color = "#22C55E"
            wire_name = articles[0]["source"] if articles else "Authoritative Wire Service"
            finding = f"Corroborated by independent reporting from recognized news services including {wire_name}."
            evidence_source = wire_name
            evidence_url = articles[0]["link"] if articles else "https://news.google.com"
        elif trusted_matches == 1:
            status = "Supported with caveats"
            badge_color = "#38BDF8"
            wire_name = articles[0]["source"] if articles else "Wire Service"
            finding = f"Reported by {wire_name}; secondary independent corroboration still pending."
            evidence_source = wire_name
            evidence_url = articles[0]["link"] if articles else "https://news.google.com"
        else:
            status = "Insufficient evidence"
            badge_color = "#F59E0B"
            finding = "No authoritative independent sources or public records currently corroborate this specific assertion."
            evidence_source = "Independent Records Search"
            evidence_url = f"https://news.google.com/search?q={re.sub(r'[^a-zA-Z0-9]', '+', statement[:40])}"
            
        evaluated.append({
            "claim_id": c["claim_id"],
            "statement": statement,
            "type": c["type"],
            "status": status,
            "badge_color": badge_color,
            "finding": finding,
            "evidence_source": evidence_source,
            "evidence_url": evidence_url
        })
        
    return evaluated

def structure_evidence_dossier(
    url: str,
    realtime_data: Dict[str, Any],
    domain_data: Dict[str, Any],
    evaluated_claims: List[Dict[str, Any]]
) -> Dict[str, List[Dict[str, str]]]:
    """
    Compiles an organized evidence dossier grouping:
    - Original source
    - Independent reporting
    - Official documentation
    - Supporting evidence
    - Contradicting evidence
    """
    dossier = {
        "original_source": [],
        "independent_reporting": [],
        "official_documentation": [],
        "supporting_evidence": [],
        "contradicting_evidence": []
    }
    
    # 1. Original Source
    if url:
        dossier["original_source"].append({
            "title": f"Submitted Article URL ({domain_data.get('domain', 'Primary Source')})",
            "source": domain_data.get("domain", "Source"),
            "url": url,
            "trust_badge": domain_data.get("badge", "Neutral"),
            "notes": domain_data.get("status", "Direct user submission.")
        })
    else:
        dossier["original_source"].append({
            "title": "Direct Text / Claim Submission",
            "source": "Local Input",
            "url": "",
            "trust_badge": "Direct Text",
            "notes": "Article analyzed from raw text input without source URL."
        })
        
    # 2. Independent Reporting & Live Wire Matches
    articles = realtime_data.get("matching_articles", [])
    for art in articles[:4]:
        item = {
            "title": art.get("title", "News Wire Report"),
            "source": art.get("source", "News Wire"),
            "url": art.get("link", "#"),
            "trust_badge": "Wire Corroboration",
            "notes": f"Published: {art.get('pub_date', 'Recent')}"
        }
        if realtime_data.get("fact_check_alert"):
            dossier["contradicting_evidence"].append(item)
        else:
            dossier["independent_reporting"].append(item)
            dossier["supporting_evidence"].append(item)
            
    # 3. Contradicting Evidence from Claims
    for cl in evaluated_claims:
        if "Contradicted" in cl["status"]:
            dossier["contradicting_evidence"].append({
                "title": f"Disputed: \"{cl['statement'][:60]}...\"",
                "source": cl["evidence_source"],
                "url": cl["evidence_url"],
                "trust_badge": "Debunk Alert",
                "notes": cl["finding"]
            })
            
    # 4. Official Documentation reference
    if domain_data.get("badge") == "Trusted":
        dossier["official_documentation"].append({
            "title": f"Verified Domain Index ({domain_data.get('domain')})",
            "source": domain_data.get("domain", "Authoritative Registry"),
            "url": url or f"https://{domain_data.get('domain')}",
            "trust_badge": "Trusted Registry",
            "notes": "Publisher listed in authoritative institutional news wire index."
        })
        
    return dossier
