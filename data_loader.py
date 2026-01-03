
"""
Data Loader for arXiv Scientific Papers
Handles loading and processing arXiv papers for scientific chatbot
"""

import os
import json
import glob
from pathlib import Path
from typing import List, Dict, Optional
from langchain_core.documents import Document
from arxiv_downloader import ArxivDownloader


def load_arxiv_papers(data_path="arxiv_papers", limit=500, include_full_text=False):
    """
    Load arXiv papers from metadata and create documents for vectorization
    
    Args:
        data_path: Path to arxiv_papers directory
        limit: Maximum number of papers to load
        include_full_text: Whether to include full paper text (slower)
    
    Returns:
        List of Document objects with paper content
    """
    documents = []
    downloader = ArxivDownloader(data_path)
    
    # Get metadata
    metadata = downloader.metadata["papers"]
    count = 0
    
    print(f"Loading up to {limit} arXiv papers...")
    
    for paper_id, paper_data in metadata.items():
        if count >= limit:
            break
            
        try:
            # Create comprehensive document content
            content_parts = []
            
            # Title and basic info
            content_parts.append(f"Title: {paper_data['title']}")
            content_parts.append(f"Authors: {', '.join(paper_data['authors'])}")
            content_parts.append(f"Published: {paper_data['published']}")
            content_parts.append(f"Categories: {', '.join(paper_data['categories'])}")
            content_parts.append(f"Primary Category: {paper_data['primary_category']}")
            
            # Abstract (main content for vectorization)
            content_parts.append(f"\nAbstract:\n{paper_data['abstract']}")
            
            # Research methodology and key concepts
            abstract_lower = paper_data['abstract'].lower()
            
            # Extract potential key terms and concepts
            key_concepts = extract_key_concepts(paper_data['abstract'])
            if key_concepts:
                content_parts.append(f"\nKey Concepts: {', '.join(key_concepts)}")
            
            # Research domain information
            domain_info = get_domain_specific_info(paper_data)
            if domain_info:
                content_parts.append(f"\nResearch Domain: {domain_info}")
            
            # Combine all content
            content = "\n".join(content_parts)
            

            # Enhanced metadata (ChromaDB compatible - convert lists to strings)
            metadata = {
                "source": "arXiv",
                "paper_id": paper_id,
                "title": paper_data['title'],
                "authors": ', '.join(paper_data['authors']) if isinstance(paper_data['authors'], list) else str(paper_data['authors']),
                "categories": ', '.join(paper_data['categories']) if isinstance(paper_data['categories'], list) else str(paper_data['categories']),
                "primary_category": paper_data['primary_category'],
                "published": paper_data['published'],
                "updated": paper_data['updated'],
                "key_concepts": ', '.join(key_concepts) if isinstance(key_concepts, list) else str(key_concepts),
                "doi": paper_data.get('doi', ''),
                "journal_ref": paper_data.get('journal_ref', ''),
                "pdf_url": paper_data['links']['pdf'],
                "abs_url": paper_data['links']['abs'],
                "domain": get_research_domain(paper_data['primary_category']),
                "year": paper_data['published'][:4] if paper_data['published'] else '',
                "research_focus": categorize_research_focus(paper_data['abstract'])
            }
            
            # Create document
            documents.append(Document(page_content=content, metadata=metadata))
            count += 1
            
            if count % 50 == 0:
                print(f"Loaded {count} papers...")
                
        except Exception as e:
            print(f"Error loading paper {paper_id}: {e}")
            continue
    
    print(f"Successfully loaded {len(documents)} papers")
    return documents


def extract_key_concepts(text: str) -> List[str]:
    """Extract key research concepts from text using simple heuristics"""
    import re
    
    # Common research terms and patterns
    research_terms = [
        'neural network', 'machine learning', 'deep learning', 'artificial intelligence',
        'natural language processing', 'computer vision', 'reinforcement learning',
        'transformer', 'attention mechanism', 'convolutional neural network',
        'recurrent neural network', 'generative adversarial network', 'variational autoencoder',
        'support vector machine', 'random forest', 'gradient descent', 'backpropagation',
        'optimization', 'algorithm', 'framework', 'methodology', 'approach',
        'evaluation', 'performance', 'benchmark', 'dataset', 'experiment',
        'baseline', 'state-of-the-art', 'novel', 'proposed', 'architecture',
        'model', 'feature', 'representation', 'embedding', 'tokenization'
    ]
    
    text_lower = text.lower()
    found_concepts = []
    
    # Find research terms in text
    for term in research_terms:
        if term in text_lower:
            found_concepts.append(term.title())
    
    # Extract capitalized terms that might be technical concepts
    technical_terms = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
    found_concepts.extend(technical_terms[:5])  # Limit to top 5
    
    # Remove duplicates and return unique concepts
    return list(set(found_concepts))[:10]  # Return max 10 concepts


def get_domain_specific_info(paper_data: Dict) -> str:
    """Get domain-specific information based on paper categories"""
    primary_cat = paper_data['primary_category']
    
    domain_info = {
        'cs.AI': 'Artificial Intelligence Research - Focus on intelligent systems, reasoning, and decision making',
        'cs.LG': 'Machine Learning Research - Statistical learning, pattern recognition, and predictive modeling',
        'cs.CV': 'Computer Vision Research - Image processing, visual recognition, and multimedia analysis',
        'cs.CL': 'Computational Linguistics Research - Natural language understanding and generation',
        'cs.SE': 'Software Engineering Research - Software development methodologies and tools',
        'cs.NE': 'Neural Computing Research - Brain-inspired computing and evolutionary algorithms',
        'cs.OS': 'Operating Systems Research - System software and resource management',
        'cs.DB': 'Database Systems Research - Data management and storage systems',
        'cs.HC': 'Human-Computer Interaction Research - User interface design and usability',
        'cs.CR': 'Cryptography Research - Security protocols and information protection'
    }
    
    return domain_info.get(primary_cat, 'Computer Science Research')


def get_research_domain(category: str) -> str:
    """Map arXiv categories to broader research domains"""
    domain_mapping = {
        'cs.AI': 'Artificial Intelligence',
        'cs.LG': 'Machine Learning', 
        'cs.CV': 'Computer Vision',
        'cs.CL': 'Natural Language Processing',
        'cs.SE': 'Software Engineering',
        'cs.NE': 'Neural Computing',
        'cs.OS': 'Operating Systems',
        'cs.DB': 'Database Systems',
        'cs.HC': 'Human-Computer Interaction',
        'cs.CR': 'Cryptography and Security'
    }
    
    return domain_mapping.get(category, 'Computer Science')


def categorize_research_focus(abstract: str) -> str:
    """Categorize the research focus based on abstract content"""
    abstract_lower = abstract.lower()
    
    # Define focus categories and their keywords
    focus_categories = {
        'Theoretical': ['theory', 'theoretical', 'proof', 'mathematical', 'formal', 'analysis'],
        'Applied': ['application', 'implement', 'system', 'tool', 'framework', 'platform'],
        'Experimental': ['experiment', 'evaluation', 'benchmark', 'dataset', 'performance', 'results'],
        'Methodological': ['method', 'algorithm', 'approach', 'technique', 'procedure', 'strategy']
    }
    
    for focus, keywords in focus_categories.items():
        if any(keyword in abstract_lower for keyword in keywords):
            return focus
    
    return 'General'



def load_papers_by_category(data_path="arxiv_papers", category="cs.AI", limit=100):
    """Load papers from a specific category"""
    downloader = ArxivDownloader(data_path)
    papers = downloader.get_papers_by_category(category)
    
    documents = []
    count = 0
    
    for paper_data in papers[:limit]:
        content = f"""
Title: {paper_data['title']}
Authors: {', '.join(paper_data['authors'])}
Category: {paper_data['primary_category']}
Abstract: {paper_data['abstract']}
"""
        
        metadata = {
            "source": "arXiv",
            "category": str(category),
            "research_domain": get_research_domain(category)
        }
        
        documents.append(Document(page_content=content, metadata=metadata))
        count += 1
    
    return documents


def create_concept_documents(data_path="arxiv_papers"):
    """Create documents focused on research concepts for concept explanation"""
    downloader = ArxivDownloader(data_path)
    concept_docs = []
    
    # Group papers by concepts
    concept_papers = {}
    
    for paper_id, paper_data in downloader.metadata["papers"].items():
        concepts = extract_key_concepts(paper_data['abstract'])
        
        for concept in concepts:
            if concept not in concept_papers:
                concept_papers[concept] = []
            concept_papers[concept].append(paper_data)
    
    # Create concept-focused documents
    for concept, papers in concept_papers.items():
        if len(papers) >= 3:  # Only create if multiple papers discuss the concept
            
            # Combine abstracts that mention this concept
            relevant_content = []
            for paper in papers[:10]:  # Limit to 10 papers per concept
                relevant_content.append(f"Title: {paper['title']}\nAbstract: {paper['abstract']}")
            
            content = f"Concept: {concept}\n\nResearch Papers discussing {concept}:\n\n" + "\n\n".join(relevant_content)
            
            metadata = {
                "source": "arXiv",
                "concept": concept,
                "paper_count": len(papers),
                "related_papers": [p['title'] for p in papers[:5]]
            }
            
            concept_docs.append(Document(page_content=content, metadata=metadata))
    
    return concept_docs


if __name__ == "__main__":
    # Test loading
    print("Testing arXiv data loader...")
    
    # Load sample papers
    docs = load_arxiv_papers(limit=50)
    print(f"Loaded {len(docs)} documents")
    
    # Test concept extraction
    if docs:
        sample_doc = docs[0]
        print(f"\nSample document:")
        print(f"Title: {sample_doc.metadata['title']}")
        print(f"Key Concepts: {sample_doc.metadata['key_concepts']}")
        print(f"Research Domain: {sample_doc.metadata['domain']}")
        print(f"Content preview: {sample_doc.page_content[:200]}...")


