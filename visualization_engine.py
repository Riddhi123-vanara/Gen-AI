"""
Research Network Visualization Engine
Creates network graphs and visualizations for scientific research
"""

import networkx as nx
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import Counter, defaultdict
import community as community_louvain
from arxiv_downloader import ArxivDownloader
from concept_extractor import ConceptExtractor
from search_engine import ScientificSearchEngine


class ResearchVisualizationEngine:
    """Creates network visualizations for research papers and concepts"""
    
    def __init__(self):
        self.concept_extractor = ConceptExtractor()
        self.search_engine = ScientificSearchEngine()
        
    def create_concept_network(self, papers: List[Dict], min_cooccurrence: int = 2) -> nx.Graph:
        """Create a network graph of research concepts from papers"""
        
        G = nx.Graph()
        concept_papers = defaultdict(list)
        
        # Extract concepts from all papers
        for i, paper in enumerate(papers):
            abstract = paper.get('abstract', '')
            title = paper.get('title', '')
            
            # Extract key concepts
            concepts = self.concept_extractor.extract_key_terms(abstract, top_n=15)
            
            # Add paper-concept relationships
            paper_id = f"paper_{i}"
            G.add_node(paper_id, type='paper', title=title, size=20)
            
            for concept, score in concepts:
                concept_papers[concept].append(paper_id)
                G.add_node(concept, type='concept', size=score*100)
        
        # Add concept-concept edges based on co-occurrence
        concept_list = list(concept_papers.keys())
        for i in range(len(concept_list)):
            for j in range(i + 1, len(concept_list)):
                concept1, concept2 = concept_list[i], concept_list[j]
                
                # Calculate co-occurrence
                papers1 = set(concept_papers[concept1])
                papers2 = set(concept_papers[concept2])
                cooccurrence = len(papers1.intersection(papers2))
                
                if cooccurrence >= min_cooccurrence:
                    G.add_edge(concept1, concept2, weight=cooccurrence, type='cooccurrence')
        
        # Add paper-concept edges
        for concept, paper_ids in concept_papers.items():
            for paper_id in paper_ids:
                G.add_edge(paper_id, concept, weight=1, type='contains')
        
        return G
    
    def create_author_network(self, papers: List[Dict], min_collaborations: int = 1) -> nx.Graph:
        """Create a network graph of author collaborations"""
        
        G = nx.Graph()
        author_papers = defaultdict(list)
        
        # Extract authors and their papers
        for i, paper in enumerate(papers):
            authors = paper.get('authors', [])
            paper_id = f"paper_{i}"
            
            for author in authors:
                author_papers[author].append(paper_id)
        
        # Add author nodes
        for author, paper_ids in author_papers.items():
            G.add_node(author, type='author', paper_count=len(paper_ids), size=len(paper_ids)*10)
        
        # Add collaboration edges
        author_list = list(author_papers.keys())
        for i in range(len(author_list)):
            for j in range(i + 1, len(author_list)):
                author1, author2 = author_list[i], author_list[j]
                
                # Find common papers
                papers1 = set(author_papers[author1])
                papers2 = set(author_papers[author2])
                common_papers = papers1.intersection(papers2)
                
                if len(common_papers) >= min_collaborations:
                    G.add_edge(author1, author2, weight=len(common_papers), 
                             common_papers=list(common_papers))
        
        return G
    
    def create_research_domain_network(self, papers: List[Dict]) -> nx.Graph:
        """Create a network showing research domain relationships"""
        
        G = nx.Graph()
        
        # Group papers by domains
        domain_papers = defaultdict(list)
        
        for i, paper in enumerate(papers):
            categories = paper.get('categories', [])
            primary_category = paper.get('primary_category', '')
            
            if primary_category:
                domain_papers[primary_category].append(f"paper_{i}")
            
            # Add category relationships
            for category in categories:
                if category != primary_category:
                    G.add_edge(primary_category, category, type='category_relationship')
        
        # Add domain nodes
        for domain, paper_ids in domain_papers.items():
            domain_name = self._get_domain_name(domain)
            G.add_node(domain_name, type='domain', paper_count=len(paper_ids), 
                      size=len(paper_ids)*5)
        
        return G
    
    def visualize_concept_network(self, papers: List[Dict], layout: str = "spring") -> go.Figure:
        """Create interactive concept network visualization"""
        
        G = self.create_concept_network(papers)
        
        if len(G.nodes) == 0:
            return go.Figure()
        
        # Create layout
        if layout == "spring":
            pos = nx.spring_layout(G, k=1, iterations=50)
        elif layout == "circular":
            pos = nx.circular_layout(G)
        elif layout == "hierarchical":
            pos = nx.nx_agraph.graphviz_layout(G, prog='dot')
        else:
            pos = nx.random_layout(G)
        
        # Prepare node traces
        node_x = []
        node_y = []
        node_text = []
        node_color = []
        node_size = []
        
        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            
            node_type = G.nodes[node].get('type', 'unknown')
            
            if node_type == 'paper':
                node_text.append(f"Paper: {G.nodes[node].get('title', 'Unknown')[:50]}...")
                node_color.append('lightblue')
                node_size.append(8)
            elif node_type == 'concept':
                node_text.append(f"Concept: {node}")
                node_color.append('orange')
                node_size.append(max(10, G.nodes[node].get('size', 10)))
            else:
                node_text.append(str(node))
                node_color.append('gray')
                node_size.append(10)
        
        # Create node trace
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            hoverinfo='text',
            text=[node for node in G.nodes()],
            textposition="middle center",
            hovertext=node_text,
            marker=dict(
                showscale=True,
                colorscale='Viridis',
                reversescale=True,
                color=node_color,
                size=node_size,
                colorbar=dict(
                    thickness=15,
                    len=0.5,
                    x=1.05,
                    title="Node Types"
                ),
                line=dict(width=2)
            )
        )
        
        # Create edge traces
        edge_x = []
        edge_y = []
        
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            mode='lines',
            line=dict(width=0.5, color='#888'),
            hoverinfo='none'
        )
        
        # Create figure
        fig = go.Figure(data=[edge_trace, node_trace],
                       layout=go.Layout(
                           title='Research Concept Network',
                           titlefont_size=16,
                           showlegend=False,
                           hovermode='closest',
                           margin=dict(b=20,l=5,r=5,t=40),
                           annotations=[ dict(
                               text="Nodes represent papers (blue) and concepts (orange)",
                               showarrow=False,
                               xref="paper", yref="paper",
                               x=0.005, y=-0.002,
                               xanchor="left", yanchor="bottom",
                               font=dict(size=12)
                           )],
                           xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
                       ))
        
        return fig
    
    def visualize_author_network(self, papers: List[Dict]) -> go.Figure:
        """Create interactive author collaboration network"""
        
        G = self.create_author_network(papers)
        
        if len(G.nodes) == 0:
            return go.Figure()
        
        # Create layout
        pos = nx.spring_layout(G, k=3, iterations=50)
        
        # Prepare node information
        node_x = []
        node_y = []
        node_text = []
        node_size = []
        
        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            
            paper_count = G.nodes[node].get('paper_count', 1)
            node_text.append(f"Author: {node}<br>Papers: {paper_count}")
            node_size.append(paper_count * 5)
        
        # Create edge information
        edge_x = []
        edge_y = []
        edge_info = []
        
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            
            weight = G.edges[edge].get('weight', 1)
            edge_info.append(f"Collaborations: {weight}")
        
        # Create traces
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            mode='lines',
            line=dict(width=1, color='lightgray'),
            hoverinfo='none'
        )
        
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers',
            hoverinfo='text',
            hovertext=node_text,
            marker=dict(
                size=node_size,
                color='lightcoral',
                line=dict(width=2, color='darkred')
            )
        )
        
        # Create figure
        fig = go.Figure(data=[edge_trace, node_trace],
                       layout=go.Layout(
                           title='Author Collaboration Network',
                           titlefont_size=16,
                           showlegend=False,
                           hovermode='closest',
                           margin=dict(b=20,l=5,r=5,t=40),
                           xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
                       ))
        
        return fig
    
    def create_research_trend_chart(self, papers: List[Dict]) -> go.Figure:
        """Create a chart showing research trends over time"""
        
        # Extract publication dates and categories
        date_category_data = []
        
        for paper in papers:
            published = paper.get('published', '')
            categories = paper.get('categories', [])
            
            if published and categories:
                try:
                    from datetime import datetime
                    year = datetime.fromisoformat(published.replace('Z', '+00:00')).year
                    
                    for category in categories:
                        date_category_data.append({
                            'year': year,
                            'category': category,
                            'count': 1
                        })
                except:
                    continue
        
        # Create DataFrame and aggregate
        df = pd.DataFrame(date_category_data)
        if df.empty:
            return go.Figure()
        
        # Group by year and category
        trend_data = df.groupby(['year', 'category']).size().reset_index(name='count')
        
        # Create line chart
        fig = px.line(trend_data, 
                     x='year', 
                     y='count', 
                     color='category',
                     title='Research Trends by Category Over Time',
                     labels={'count': 'Number of Papers', 'year': 'Publication Year'})
        
        fig.update_layout(
            hovermode='x unified',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        return fig
    
    def create_concept_frequency_chart(self, papers: List[Dict], top_n: int = 20) -> go.Figure:
        """Create a bar chart of most frequent concepts"""
        
        all_concepts = []
        
        for paper in papers:
            abstract = paper.get('abstract', '')
            concepts = self.concept_extractor.extract_key_terms(abstract, top_n=top_n)
            
            for concept, score in concepts:
                all_concepts.append(concept)
        
        # Count concept frequencies
        concept_counts = Counter(all_concepts)
        top_concepts = concept_counts.most_common(top_n)
        
        if not top_concepts:
            return go.Figure()
        
        concepts, counts = zip(*top_concepts)
        
        # Create bar chart
        fig = go.Figure(data=[
            go.Bar(x=list(concepts), y=list(counts), 
                   marker_color='steelblue')
        ])
        
        fig.update_layout(
            title=f'Top {top_n} Most Frequent Research Concepts',
            xaxis_title='Concepts',
            yaxis_title='Frequency',
            xaxis={'tickangle': 45}
        )
        
        return fig
    
    def create_research_domain_distribution(self, papers: List[Dict]) -> go.Figure:
        """Create a pie chart showing research domain distribution"""
        
        domain_counts = defaultdict(int)
        
        for paper in papers:
            primary_category = paper.get('primary_category', '')
            if primary_category:
                domain_name = self._get_domain_name(primary_category)
                domain_counts[domain_name] += 1
        
        if not domain_counts:
            return go.Figure()
        
        domains = list(domain_counts.keys())
        counts = list(domain_counts.values())
        
        # Create pie chart
        fig = go.Figure(data=[go.Pie(
            labels=domains,
            values=counts,
            hole=0.3,
            marker_colors=px.colors.qualitative.Set3
        )])
        
        fig.update_layout(
            title='Research Domain Distribution',
            annotations=[dict(text='Domains', x=0.5, y=0.5, font_size=20, showarrow=False)]
        )
        
        return fig
    
    def create_citation_network_simulation(self, papers: List[Dict], sample_size: int = 50) -> go.Figure:
        """Create a simulated citation network visualization"""
        
        # Sample papers if too many
        if len(papers) > sample_size:
            papers = papers[:sample_size]
        
        G = nx.Graph()
        
        # Create nodes
        for i, paper in enumerate(papers):
            title = paper.get('title', f'Paper {i}')
            category = paper.get('primary_category', 'unknown')
            G.add_node(i, title=title, category=category)
        
        # Simulate citation relationships based on similarity
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        
        abstracts = [paper.get('abstract', '') for paper in papers]
        
        # Create TF-IDF vectors
        vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(abstracts)
        
        # Calculate similarity and add edges
        similarity_matrix = cosine_similarity(tfidf_matrix)
        
        for i in range(len(papers)):
            for j in range(i + 1, len(papers)):
                similarity = similarity_matrix[i][j]
                if similarity > 0.1:  # Threshold for "citation"
                    G.add_edge(i, j, weight=similarity)
        
        # Create layout
        pos = nx.spring_layout(G, k=2, iterations=50)
        
        # Prepare node information
        node_x = []
        node_y = []
        node_text = []
        node_color = []
        node_size = []
        
        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            
            title = G.nodes[node].get('title', 'Unknown')[:50]
            category = G.nodes[node].get('category', 'unknown')
            node_text.append(f"Title: {title}<br>Category: {category}")
            
            # Color by category
            color_map = {
                'cs.AI': 'red',
                'cs.LG': 'blue',
                'cs.CV': 'green',
                'cs.CL': 'orange',
                'cs.SE': 'purple'
            }
            node_color.append(color_map.get(category, 'gray'))
            
            # Size by degree centrality
            centrality = nx.degree_centrality(G)
            node_size.append(centrality[node] * 100 + 10)
        
        # Create edge traces
        edge_x = []
        edge_y = []
        
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            mode='lines',
            line=dict(width=0.5, color='lightgray'),
            hoverinfo='none'
        )
        
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers',
            hoverinfo='text',
            hovertext=node_text,
            marker=dict(
                size=node_size,
                color=node_color,
                line=dict(width=1, color='white')
            )
        )
        
        # Create figure
        fig = go.Figure(data=[edge_trace, node_trace],
                       layout=go.Layout(
                           title='Citation Network Simulation',
                           titlefont_size=16,
                           showlegend=False,
                           hovermode='closest',
                           margin=dict(b=20,l=5,r=5,t=40),
                           xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
                       ))
        
        return fig
    
    def _get_domain_name(self, category: str) -> str:
        """Map arXiv category to readable domain name"""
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
        
        return domain_mapping.get(category, category)


def create_research_visualizations(papers: List[Dict]) -> Dict[str, go.Figure]:
    """Create all visualizations for a collection of papers"""
    
    engine = ResearchVisualizationEngine()
    visualizations = {}
    
    print("Creating research visualizations...")
    
    try:
        # Concept network
        visualizations['concept_network'] = engine.visualize_concept_network(papers)
        
        # Author network
        visualizations['author_network'] = engine.visualize_author_network(papers)
        
        # Research trends
        visualizations['trends'] = engine.create_research_trend_chart(papers)
        
        # Concept frequency
        visualizations['concept_frequency'] = engine.create_concept_frequency_chart(papers)
        
        # Domain distribution
        visualizations['domain_distribution'] = engine.create_research_domain_distribution(papers)
        
        # Citation network simulation
        visualizations['citation_network'] = engine.create_citation_network_simulation(papers)
        
        print(f"Created {len(visualizations)} visualizations")
        
    except Exception as e:
        print(f"Error creating visualizations: {e}")
    
    return visualizations


if __name__ == "__main__":
    # Test the visualization engine
    print("Testing Research Visualization Engine...")
    
    # Sample papers for testing
    sample_papers = [
        {
            'title': 'Deep Learning for Natural Language Processing',
            'abstract': 'This paper presents a novel neural network architecture for NLP tasks.',
            'authors': ['John Smith', 'Jane Doe'],
            'categories': ['cs.CL', 'cs.LG'],
            'primary_category': 'cs.CL',
            'published': '2023-01-01T00:00:00Z'
        },
        {
            'title': 'Computer Vision using Transformers',
            'abstract': 'We propose a transformer-based approach for image classification.',
            'authors': ['Alice Johnson', 'John Smith'],
            'categories': ['cs.CV', 'cs.LG'],
            'primary_category': 'cs.CV',
            'published': '2023-02-01T00:00:00Z'
        }
    ]
    
    # Create visualizations
    viz_engine = ResearchVisualizationEngine()
    visualizations = create_research_visualizations(sample_papers)
    
    print(f"Created {len(visualizations)} visualizations")
    for name, fig in visualizations.items():
        print(f"- {name}: {fig}")

