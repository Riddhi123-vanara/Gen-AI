
"""
Paper Summarizer for Scientific Research
Generates comprehensive summaries of arXiv papers
"""

import re
import nltk
from typing import List, Dict, Tuple
from collections import Counter
from langchain_core.documents import Document
from concept_extractor import ConceptExtractor


class PaperSummarizer:
    """Advanced paper summarization for scientific papers"""
    
    def __init__(self):
        self.concept_extractor = ConceptExtractor()
        
        # Download required NLTK data
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('averaged_perceptron_tagger', quiet=True)
        except:
            print("Warning: Some NLTK downloads failed")
        
        # Academic writing patterns
        self.section_patterns = {
            'introduction': r'(?:introduction|background|overview)',
            'methodology': r'(?:method|methodology|approach|algorithm|technique|procedure)',
            'results': r'(?:result|evaluation|experiment|performance|outcome)',
            'conclusion': r'(?:conclusion|summary|discussion|implication|future work)'
        }
        
        # Summary templates for different research types
        self.summary_templates = {
            'theoretical': "This theoretical study examines {problem} through {methodology}. The research contributes {contribution} and demonstrates {key_finding}.",
            'applied': "This applied research presents {problem} and proposes {solution} using {methodology}. The system achieves {performance} and shows {application}.",
            'experimental': "This experimental study evaluates {problem} through {methodology}. Results show {results} with {performance} compared to {baseline}.",
            'methodological': "This methodological paper introduces {method} for {problem}. The approach {advantage} and enables {capability}."
        }
    
    def extract_paper_structure(self, text: str) -> Dict[str, str]:
        """Extract paper sections based on common academic patterns"""
        
        sections = {}
        text_lower = text.lower()
        
        # Find section boundaries
        section_starts = {}
        for section_name, pattern in self.section_patterns.items():
            matches = list(re.finditer(pattern, text_lower))
            if matches:
                section_starts[section_name] = matches[0].start()
        
        # Sort sections by position
        sorted_sections = sorted(section_starts.items(), key=lambda x: x[1])
        
        # Extract section content
        for i, (section_name, start_pos) in enumerate(sorted_sections):
            if i < len(sorted_sections) - 1:
                next_start = sorted_sections[i + 1][1]
                section_text = text[start_pos:next_start]
            else:
                section_text = text[start_pos:]
            
            sections[section_name] = section_text.strip()
        
        return sections
    
    def extract_research_elements(self, abstract: str) -> Dict[str, str]:
        """Extract key research elements from abstract"""
        
        elements = {
            'problem': '',
            'methodology': '',
            'contribution': '',
            'results': '',
            'applications': '',
            'limitations': ''
        }
        
        # Problem identification patterns
        problem_patterns = [
            r'(?:address|tackle|solve|handle|focus on|target)\s+([^.]+)',
            r'(?:problem|challenge|issue|gap|limitation)\s+([^.]+)',
            r'(?:need|requirement|demand)\s+([^.]+)'
        ]
        
        for pattern in problem_patterns:
            match = re.search(pattern, abstract.lower())
            if match:
                elements['problem'] = match.group(1).strip()
                break
        
        # Methodology patterns
        method_patterns = [
            r'(?:propose|present|introduce|develop|design|implement)\s+([^.]+)',
            r'(?:method|approach|algorithm|technique|framework|system)\s+([^.]+)',
            r'(?:using|utilizing|employing)\s+([^.]+)'
        ]
        
        for pattern in method_patterns:
            match = re.search(pattern, abstract.lower())
            if match:
                elements['methodology'] = match.group(1).strip()
                break
        
        # Contribution patterns
        contrib_patterns = [
            r'(?:contribution|contribution is|main contribution)\s+([^.]+)',
            r'(?:novel|new|innovative|original)\s+([^.]+)',
            r'(?:first|initial|initial work)\s+([^.]+)'
        ]
        
        for pattern in contrib_patterns:
            match = re.search(pattern, abstract.lower())
            if match:
                elements['contribution'] = match.group(1).strip()
                break
        
        # Results patterns
        result_patterns = [
            r'(?:results?|findings?)\s+([^.]+)',
            r'(?:achieve|obtain|reach|reach)\s+([^.]+)',
            r'(?:performance|accuracy|improvement)\s+([^.]+)',
            r'(?:outperform|surpass|exceed)\s+([^.]+)'
        ]
        
        for pattern in result_patterns:
            match = re.search(pattern, abstract.lower())
            if match:
                elements['results'] = match.group(1).strip()
                break
        
        # Applications patterns
        app_patterns = [
            r'(?:application|domain|field)\s+([^.]+)',
            r'(?:used in|applied to|employed in)\s+([^.]+)',
            r'(?:useful for|beneficial for|suitable for)\s+([^.]+)'
        ]
        
        for pattern in app_patterns:
            match = re.search(pattern, abstract.lower())
            if match:
                elements['applications'] = match.group(1).strip()
                break
        
        return elements
    
    def categorize_paper_type(self, abstract: str) -> str:
        """Categorize paper type based on content"""
        abstract_lower = abstract.lower()
        
        # Theoretical indicators
        theoretical_indicators = ['theorem', 'proof', 'lemma', 'mathematical', 'formal', 'theoretical']
        if any(indicator in abstract_lower for indicator in theoretical_indicators):
            return 'theoretical'
        
        # Applied indicators
        applied_indicators = ['system', 'application', 'implementation', 'tool', 'framework']
        if any(indicator in abstract_lower for indicator in applied_indicators):
            return 'applied'
        
        # Experimental indicators
        experimental_indicators = ['experiment', 'evaluation', 'benchmark', 'performance', 'result']
        if any(indicator in abstract_lower for indicator in experimental_indicators):
            return 'experimental'
        
        # Methodological indicators
        methodological_indicators = ['method', 'algorithm', 'approach', 'technique']
        if any(indicator in abstract_lower for indicator in methodological_indicators):
            return 'methodological'
        
        return 'general'
    
    def generate_structured_summary(self, paper_data: Dict) -> Dict[str, str]:
        """Generate a comprehensive structured summary"""
        
        title = paper_data.get('title', '')
        abstract = paper_data.get('abstract', '')

        authors = paper_data.get('authors', [])
        categories = paper_data.get('categories', [])
        published = paper_data.get('published', '')
        
        # Handle string vs list authors and categories
        authors_str = ', '.join(authors) if isinstance(authors, list) else str(authors) if authors else 'Authors not listed'
        categories_str = ', '.join(categories) if isinstance(categories, list) else str(categories) if categories else 'Categories not specified'
        
        # Extract research elements
        elements = self.extract_research_elements(abstract)
        
        # Categorize paper type
        paper_type = self.categorize_paper_type(abstract)
        
        # Extract concepts and methodology
        concepts = self.concept_extractor.extract_concepts_by_category(abstract)
        methodology = self.concept_extractor.extract_research_methodology(abstract)
        complexity = self.concept_extractor.analyze_text_complexity(abstract)
        
        # Generate summary components
        summary_components = {
            'title': title,
            'paper_type': paper_type,
            'research_domain': ', '.join(concepts.keys()) if concepts else 'General',
            'key_concepts': self._format_concepts(concepts),
            'problem_statement': elements['problem'] or 'Not clearly stated',
            'methodology': elements['methodology'] or 'Not specified',
            'contribution': elements['contribution'] or 'Not clearly defined',
            'main_results': elements['results'] or 'Results not specified',
            'applications': elements['applications'] or 'Applications not mentioned',
            'technical_approach': self._format_methodology(methodology),
            'complexity_level': self._assess_complexity(complexity),
            'authors': authors_str,
            'publication_date': published[:10] if published else 'Date not available',
            'categories': categories_str
        }
        
        return summary_components
    
    def generate_lay_summary(self, paper_data: Dict) -> str:
        """Generate a layperson-friendly summary"""
        
        title = paper_data.get('title', '')
        abstract = paper_data.get('abstract', '')
        elements = self.extract_research_elements(abstract)
        concepts = self.concept_extractor.extract_concepts_by_category(abstract)
        
        # Simplified problem statement
        problem = elements['problem'] or "a significant challenge in the field"
        
        # Simplified methodology
        method = elements['methodology'] or "an innovative approach"
        
        # Simplified results
        results = elements['results'] or "promising results"
        
        # Generate accessible summary
        domain = list(concepts.keys())[0] if concepts else "computer science"
        
        lay_summary = f"""
**What this study is about:**
{title} is a research paper that addresses {problem}.

**How they did it:**
The researchers used {method} to tackle this challenge.

**What they found:**
{results}.

**Why it matters:**
This work contributes to the field of {domain} and could have practical applications in various areas.

**Key takeaway:**
This research provides new insights and potentially opens up new possibilities for future development in {domain}.
"""
        
        return lay_summary.strip()
    
    def generate_technical_summary(self, paper_data: Dict) -> str:
        """Generate a technically detailed summary"""
        
        summary_components = self.generate_structured_summary(paper_data)
        
        technical_summary = f"""
**Paper Classification:** {summary_components['paper_type'].title()} Research
**Research Domains:** {summary_components['research_domain']}

**Problem Statement:**
{summary_components['problem_statement']}

**Methodology & Technical Approach:**
{summary_components['methodology']}

**Technical Implementation:**
{summary_components['technical_approach']}

**Key Contributions:**
{summary_components['contribution']}

**Experimental Results:**
{summary_components['main_results']}

**Complexity Assessment:**
{summary_components['complexity_level']}

**Publication Details:**
- Authors: {summary_components['authors']}
- Date: {summary_components['publication_date']}
- Categories: {summary_components['categories']}

**Key Concepts:** {summary_components['key_concepts']}
"""
        
        return technical_summary.strip()
    
    def compare_papers(self, paper1: Dict, paper2: Dict) -> Dict[str, str]:
        """Compare two papers and generate comparison insights"""
        
        # Extract components
        comp1 = self.generate_structured_summary(paper1)
        comp2 = self.generate_structured_summary(paper2)
        
        comparison = {
            'paper1_title': comp1['title'],
            'paper2_title': comp2['title'],
            'domain_overlap': [],
            'methodological_similarity': '',
            'contribution_comparison': '',
            'publication_comparison': ''
        }
        
        # Compare domains
        domains1 = set(comp1['research_domain'].split(', '))
        domains2 = set(comp2['research_domain'].split(', '))
        comparison['domain_overlap'] = list(domains1.intersection(domains2))
        
        # Compare methodologies
        method1 = comp1['technical_approach'].lower()
        method2 = comp2['technical_approach'].lower()
        
        if any(word in method1 for word in ['neural', 'deep learning', 'machine learning']) and \
           any(word in method2 for word in ['neural', 'deep learning', 'machine learning']):
            comparison['methodological_similarity'] = 'Both papers use machine learning approaches'
        elif any(word in method1 for word in ['algorithm', 'optimization']) and \
             any(word in method2 for word in ['algorithm', 'optimization']):
            comparison['methodological_similarity'] = 'Both papers focus on algorithmic solutions'
        else:
            comparison['methodological_similarity'] = 'Different methodological approaches'
        
        # Compare contributions
        contrib1 = comp1['contribution'].lower()
        contrib2 = comp2['contribution'].lower()
        
        if 'novel' in contrib1 or 'new' in contrib1:
            if 'novel' in contrib2 or 'new' in contrib2:
                comparison['contribution_comparison'] = 'Both papers claim novel contributions'
            else:
                comparison['contribution_comparison'] = 'Paper 1 emphasizes novelty more strongly'
        else:
            comparison['contribution_comparison'] = 'Different emphasis on contribution novelty'
        
        return comparison
    
    def generate_literature_review_summary(self, papers: List[Dict]) -> str:
        """Generate a summary for multiple papers (literature review style)"""
        
        if not papers:
            return "No papers available for literature review."
        
        # Generate summaries for all papers
        paper_summaries = []
        domains = set()
        methodologies = set()
        
        for paper in papers:
            summary = self.generate_structured_summary(paper)
            paper_summaries.append(summary)
            domains.add(summary['research_domain'])
            
            # Extract methodology keywords
            tech_approach = summary['technical_approach'].lower()
            if 'neural' in tech_approach or 'deep learning' in tech_approach:
                methodologies.add('Deep Learning')
            if 'algorithm' in tech_approach or 'optimization' in tech_approach:
                methodologies.add('Algorithmic')
            if 'experimental' in tech_approach or 'evaluation' in tech_approach:
                methodologies.add('Experimental')
        
        # Generate literature review summary
        review_summary = f"""
**Literature Review Summary**

This collection consists of {len(papers)} research papers spanning multiple domains: {', '.join(domains)}.

**Methodological Approaches:**
The papers employ diverse methodologies: {', '.join(methodologies)}.

**Key Research Themes:**
"""
        
        # Extract common concepts
        all_concepts = []
        for summary in paper_summaries:
            if summary['key_concepts']:
                all_concepts.extend(summary['key_concepts'].split(', '))
        
        concept_counts = Counter(all_concepts)
        top_concepts = concept_counts.most_common(5)
        
        if top_concepts:
            review_summary += "\nMost frequently discussed concepts:\n"
            for concept, count in top_concepts:
                review_summary += f"- {concept} (mentioned in {count} papers)\n"
        
        # Research trends
        review_summary += f"""
**Temporal Distribution:**
Papers published from {min([s['publication_date'] for s in paper_summaries if s['publication_date'] != 'Date not available'])} to {max([s['publication_date'] for s in paper_summaries if s['publication_date'] != 'Date not available'])}

**Research Focus Evolution:**
The collection shows evolution from foundational work to more applied and specialized research areas.
"""
        
        return review_summary
    
    def _format_concepts(self, concepts: Dict[str, List[str]]) -> str:
        """Format concepts for display"""
        if not concepts:
            return "No specific concepts identified"
        
        formatted = []
        for domain, concept_list in concepts.items():
            if concept_list:
                formatted.append(f"{domain}: {', '.join(concept_list[:3])}")
        
        return '; '.join(formatted) if formatted else "No specific concepts identified"
    
    def _format_methodology(self, methodology: Dict[str, List[str]]) -> str:
        """Format methodology information"""
        if not methodology:
            return "Methodology not clearly specified"
        
        formatted = []
        for category, methods in methodology.items():
            if methods:
                formatted.append(f"{category}: {', '.join(methods[:2])}")
        
        return '; '.join(formatted) if formatted else "Methodology not clearly specified"
    
    def _assess_complexity(self, complexity: Dict) -> str:
        """Assess paper complexity based on analysis"""
        if not complexity:
            return "Complexity assessment unavailable"
        
        flesch_score = complexity.get('flesch_reading_ease', 50)
        technical_density = complexity.get('technical_density', 0)
        
        if flesch_score < 30 and technical_density > 0.1:
            return "Highly technical and complex"
        elif flesch_score < 50 and technical_density > 0.05:
            return "Moderately technical"
        elif technical_density > 0.02:
            return "Accessible to technical readers"
        else:
            return "General audience friendly"


def generate_comprehensive_summary(paper_data: Dict) -> Dict[str, str]:
    """Generate multiple types of summaries for a paper"""
    
    summarizer = PaperSummarizer()
    
    return {
        'structured': summarizer.generate_structured_summary(paper_data),
        'layperson': summarizer.generate_lay_summary(paper_data),
        'technical': summarizer.generate_technical_summary(paper_data)
    }


if __name__ == "__main__":
    # Test the paper summarizer
    sample_paper = {
        'title': 'Deep Learning for Natural Language Processing: A Comprehensive Survey',
        'abstract': 'This paper presents a comprehensive survey of deep learning approaches for natural language processing tasks. We propose a novel neural architecture that leverages attention mechanisms for improved performance on sentiment analysis and machine translation. Our experimental results demonstrate significant improvements over baseline methods using cross-validation on standard datasets. The approach shows particular strength in handling long-range dependencies and multilingual scenarios.',
        'authors': ['John Smith', 'Jane Doe'],
        'categories': ['cs.CL', 'cs.LG'],
        'published': '2023-10-15T10:00:00Z'
    }
    
    print("Testing Paper Summarizer...")
    
    # Test structured summary
    structured = generate_comprehensive_summary(sample_paper)
    print("Structured Summary:")
    print(structured['structured'])
    print("\n" + "="*50 + "\n")
    
    print("Lay Summary:")
    print(structured['layperson'])
    print("\n" + "="*50 + "\n")
    
    print("Technical Summary:")
    print(structured['technical'])

