


"""
arXiv Scientific Research Chatbot
Comprehensive interface for scientific literature analysis and Q&A
"""

import streamlit as st
import os
import json
import time
from datetime import datetime
from typing import Dict, List
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Import our custom modules
from arxiv_downloader import ArxivDownloader
from search_engine import ScientificSearchEngine
from concept_extractor import ConceptExtractor
from paper_summarizer import PaperSummarizer, generate_comprehensive_summary
from visualization_engine import ResearchVisualizationEngine, create_research_visualizations
from data_loader import load_arxiv_papers
from create_vector_db import create_enhanced_vector_db

# --- Setup ---
st.set_page_config(
    page_title="arXiv Scientific Research Chatbot", 
    layout="wide",
    page_icon="🔬"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
    
    .paper-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
        border-left: 4px solid #764ba2;
    }
    
    .concept-tag {
        background: #667eea;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 15px;
        font-size: 0.8rem;
        margin: 0.1rem;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# --- Initialize Session State ---
if "search_engine" not in st.session_state:
    st.session_state.search_engine = None
if "arxiv_downloader" not in st.session_state:
    st.session_state.arxiv_downloader = ArxivDownloader()
if "papers_data" not in st.session_state:
    st.session_state.papers_data = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Helper Functions ---
@st.cache_data
def load_papers_data():
    """Load papers data with caching"""
    try:
        papers_data = load_arxiv_papers(limit=200)
        return papers_data
    except Exception as e:
        st.error(f"Error loading papers: {e}")
        return []

@st.cache_resource
def initialize_search_engine():
    """Initialize search engine with caching"""
    try:
        search_engine = ScientificSearchEngine()
        return search_engine
    except Exception as e:
        st.error(f"Error initializing search engine: {e}")
        return None

def get_research_explanation(query: str, papers: List[Dict]) -> str:
    """Generate research-focused explanation using LLM and papers"""
    
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    if not GOOGLE_API_KEY or GOOGLE_API_KEY == "your_api_key_here":
        return "Google API Key not configured. Please set GOOGLE_API_KEY in .env file for enhanced explanations."
    
    try:
        import google.generativeai as genai
        genai.configure(api_key=GOOGLE_API_KEY)
        model = genai.GenerativeModel('gemini-1.5-flash')
        
        # Get relevant papers for context
        relevant_papers = []
        search_engine = st.session_state.search_engine
        
        if search_engine:
            search_results = search_engine.semantic_search(query, top_k=5)
            relevant_papers = [result['metadata'].get('title', 'Unknown') for result in search_results]
        
        # Create context from papers
        context = ""
        for paper in papers[:5]:  # Use top 5 papers
            context += f"Title: {paper.get('title', 'Unknown')}\n"
            context += f"Abstract: {paper.get('abstract', 'No abstract available')}\n\n"
        
        prompt = f"""
        You are an expert scientific researcher. Explain the following concept/question using the research context provided:
        
        Question: {query}
        
        Research Context:
        {context}
        
        Provide a comprehensive, accurate explanation that:
        1. Explains the concept clearly
        2. References relevant research
        3. Discusses current state-of-the-art
        4. Mentions key challenges and future directions
        5. Uses appropriate technical terminology
        
        Keep the explanation accessible but scientifically rigorous.
        """
        
        response = model.generate_content(prompt)
        return response.text
        
    except Exception as e:
        return f"Error generating explanation: {str(e)}"


def format_paper_card(paper: Dict) -> str:
    """Format paper information as a card"""
    # Handle different paper data structures
    title = paper.get('title', 'Unknown Title')
    
    # Handle authors (could be string or list)
    authors_raw = paper.get('authors', ['Unknown'])
    if isinstance(authors_raw, str):
        authors_list = authors_raw.split(',')[:3]
    else:
        authors_list = authors_raw[:3]
    authors = ', '.join(authors_list)
    if isinstance(authors_raw, list) and len(authors_raw) > 3:
        authors += f" and {len(authors_raw) - 3} others"
    
    # Handle categories (could be string or list)
    categories_raw = paper.get('categories', [])
    if isinstance(categories_raw, str):
        categories = categories_raw
    else:
        categories = ', '.join(categories_raw)
    
    published = paper.get('published', 'Unknown Date')
    if published != 'Unknown Date':
        try:
            published = datetime.fromisoformat(published.replace('Z', '+00:00')).strftime('%Y-%m-%d')
        except:
            pass
    
    # Handle key concepts (could be string or list)
    concepts_raw = paper.get('key_concepts', [])
    if isinstance(concepts_raw, str):
        concepts = concepts_raw.split(',')[:5] if concepts_raw else []
    else:
        concepts = concepts_raw[:5]
    
    concepts_html = ""
    for concept in concepts:
        concepts_html += f'<span class="concept-tag">{concept}</span>'
    
    return f"""
    <div class="paper-card">
        <h4>{title}</h4>
        <p><strong>Authors:</strong> {authors}</p>
        <p><strong>Published:</strong> {published}</p>
        <p><strong>Categories:</strong> {categories}</p>
        <p><strong>Key Concepts:</strong> {concepts_html}</p>
    </div>
    """

# --- Main Application ---
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🔬 arXiv Scientific Research Chatbot</h1>
        <p>Advanced AI-powered interface for exploring and understanding scientific literature</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar Navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Feature",
        ["💬 Research Q&A", "🔍 Paper Search", "📊 Visualizations", "📚 Paper Summaries", 
         "🔬 Concept Explorer", "👥 Author Network", "📈 Research Trends", "⚙️ System Setup"]
    )
    
    # Initialize search engine
    if st.session_state.search_engine is None:
        with st.spinner("Initializing search engine..."):
            st.session_state.search_engine = initialize_search_engine()
    


    # Load papers data
    if not st.session_state.papers_data:
        with st.spinner("Loading research papers..."):
            st.session_state.papers_data = load_papers_data()
    
    # Display statistics
    if st.session_state.papers_data:
        total_papers = len(st.session_state.papers_data)
        categories = set()
        authors = set()
        
        for paper in st.session_state.papers_data:
            categories.update(paper.get('categories', []))
            authors.update(paper.get('authors', []))
        
        st.sidebar.markdown("### 📊 Database Statistics")
        st.sidebar.markdown(f"**Total Papers:** {total_papers}")
        st.sidebar.markdown(f"**Research Categories:** {len(categories)}")
        st.sidebar.markdown(f"**Authors:** {len(authors)}")
        
        # Downloader statistics
        downloader_stats = st.session_state.arxiv_downloader.get_statistics()
        st.sidebar.markdown(f"**Download Date:** {downloader_stats.get('last_updated', 'Unknown')[:10]}")
    
    # Page routing
    if page == "💬 Research Q&A":
        research_qa_page()
    elif page == "🔍 Paper Search":
        paper_search_page()
    elif page == "📊 Visualizations":
        visualizations_page()
    elif page == "📚 Paper Summaries":
        paper_summaries_page()
    elif page == "🔬 Concept Explorer":
        concept_explorer_page()
    elif page == "👥 Author Network":
        author_network_page()
    elif page == "📈 Research Trends":
        research_trends_page()
    elif page == "⚙️ System Setup":
        system_setup_page()

# --- Page Functions ---
def research_qa_page():
    st.header("💬 Research Q&A Chat")
    st.markdown("Ask questions about scientific research and get explanations based on arXiv papers.")
    
    # Chat interface
    if "research_messages" not in st.session_state:
        st.session_state.research_messages = []
    
    # Display chat history
    for message in st.session_state.research_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a research question..."):
        # Add user message
        st.session_state.research_messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Analyzing research literature..."):
                # Get explanation
                explanation = get_research_explanation(
                    prompt, 
                    st.session_state.papers_data
                )
                st.markdown(explanation)
                
                # Add to chat history
                st.session_state.research_messages.append({"role": "assistant", "content": explanation})
    
    # Quick questions
    st.markdown("### Quick Questions")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("What is Deep Learning?"):
            st.session_state.research_messages.append({"role": "user", "content": "What is Deep Learning?"})
            explanation = get_research_explanation("What is Deep Learning?", st.session_state.papers_data)
            st.session_state.research_messages.append({"role": "assistant", "content": explanation})
    
    with col2:
        if st.button("Explain Neural Networks"):
            st.session_state.research_messages.append({"role": "user", "content": "Explain Neural Networks"})
            explanation = get_research_explanation("Explain Neural Networks", st.session_state.papers_data)
            st.session_state.research_messages.append({"role": "assistant", "content": explanation})
    
    with col3:
        if st.button("What is Computer Vision?"):
            st.session_state.research_messages.append({"role": "user", "content": "What is Computer Vision?"})
            explanation = get_research_explanation("What is Computer Vision?", st.session_state.papers_data)
            st.session_state.research_messages.append({"role": "assistant", "content": explanation})

def paper_search_page():
    st.header("🔍 Advanced Paper Search")
    st.markdown("Search through arXiv papers using various criteria.")
    
    # Search interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        search_query = st.text_input("Search Query", placeholder="Enter keywords, concepts, or questions...")
        
    with col2:
        search_type = st.selectbox("Search Type", ["Semantic", "Keyword", "Category", "Author", "Date Range"])
    
    # Advanced filters
    with st.expander("Advanced Filters"):
        col1, col2 = st.columns(2)
        
        with col1:
            selected_categories = st.multiselect(
                "Research Categories",
                ["cs.AI", "cs.LG", "cs.CV", "cs.CL", "cs.SE", "cs.NE", "cs.OS", "cs.DB", "cs.HC", "cs.CR"]
            )
            
            author_search = st.text_input("Author Name", placeholder="Search by author...")
        
        with col2:
            date_range = st.date_input(
                "Publication Date Range",
                value=(datetime(2020, 1, 1), datetime.now())
            )
    
    # Perform search
    if st.button("🔍 Search Papers", type="primary") and search_query:
        with st.spinner("Searching papers..."):
            search_engine = st.session_state.search_engine
            
            if search_engine and st.session_state.papers_data:
                # Perform different types of searches
                if search_type == "Semantic":
                    results = search_engine.semantic_search(search_query, top_k=10)
                elif search_type == "Keyword":
                    results = search_engine.keyword_search([search_query])
                elif search_type == "Category" and selected_categories:
                    results = search_engine.category_filter_search(selected_categories, search_query)
                elif search_type == "Author" and author_search:
                    results = search_engine.author_search([author_search])
                else:
                    results = []
                
                # Display results
                st.subheader(f"Search Results ({len(results)} papers found)")
                
                for i, result in enumerate(results[:20]):  # Limit to 20 results
                    metadata = result.get('metadata', {})
                    
                    st.markdown(format_paper_card(metadata), unsafe_allow_html=True)
                    
                    # Add action buttons
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        if st.button(f"📖 Read Summary", key=f"summary_{i}"):
                            st.session_state.selected_paper = metadata
                            st.experimental_rerun()
                    
                    with col2:
                        if st.button(f"🔗 View arXiv", key=f"arxiv_{i}"):
                            arxiv_url = metadata.get('abs_url', '')
                            if arxiv_url:
                                st.markdown(f"[View on arXiv]({arxiv_url})")
                    
                    with col3:
                        if st.button(f"📄 Download PDF", key=f"pdf_{i}"):
                            pdf_url = metadata.get('pdf_url', '')
                            if pdf_url:
                                st.markdown(f"[Download PDF]({pdf_url})")
                    
                    st.markdown("---")

def visualizations_page():
    st.header("📊 Research Visualizations")
    st.markdown("Explore research networks, trends, and relationships through interactive visualizations.")
    
    if not st.session_state.papers_data:
        st.warning("No papers data available. Please set up the system first.")
        return
    
    # Visualization options
    viz_type = st.selectbox(
        "Select Visualization",
        ["Concept Network", "Author Collaboration Network", "Research Trends", 
         "Concept Frequency", "Domain Distribution", "Citation Network Simulation"]
    )
    
    if st.button("Generate Visualization", type="primary"):
        with st.spinner("Creating visualization..."):
            try:
                # Create visualizations
                viz_engine = ResearchVisualizationEngine()
                
                if viz_type == "Concept Network":
                    fig = viz_engine.visualize_concept_network(st.session_state.papers_data)
                elif viz_type == "Author Collaboration Network":
                    fig = viz_engine.visualize_author_network(st.session_state.papers_data)
                elif viz_type == "Research Trends":
                    fig = viz_engine.create_research_trend_chart(st.session_state.papers_data)
                elif viz_type == "Concept Frequency":
                    fig = viz_engine.create_concept_frequency_chart(st.session_state.papers_data)
                elif viz_type == "Domain Distribution":
                    fig = viz_engine.create_research_domain_distribution(st.session_state.papers_data)
                elif viz_type == "Citation Network Simulation":
                    fig = viz_engine.create_citation_network_simulation(st.session_state.papers_data)
                else:
                    fig = go.Figure()
                
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error creating visualization: {str(e)}")

def paper_summaries_page():
    st.header("📚 Paper Summaries")
    st.markdown("Generate comprehensive summaries of research papers.")
    
    # Paper selection
    if st.session_state.papers_data:
        paper_titles = [paper.get('title', 'Unknown') for paper in st.session_state.papers_data]
        selected_title = st.selectbox("Select a Paper", paper_titles)
        
        # Find selected paper
        selected_paper = None
        for paper in st.session_state.papers_data:
            if paper.get('title') == selected_title:
                selected_paper = paper
                break
        
        if selected_paper and st.button("Generate Summary", type="primary"):
            with st.spinner("Generating comprehensive summary..."):
                try:
                    summaries = generate_comprehensive_summary(selected_paper)
                    
                    # Display summaries in tabs
                    tab1, tab2, tab3 = st.tabs(["📋 Structured Summary", "👥 Lay Summary", "🔬 Technical Summary"])
                    
                    with tab1:
                        st.markdown(summaries['structured'])
                    
                    with tab2:
                        st.markdown(summaries['layperson'])
                    
                    with tab3:
                        st.markdown(summaries['technical'])
                        
                except Exception as e:
                    st.error(f"Error generating summary: {str(e)}")
    else:
        st.warning("No papers available for summarization.")

def concept_explorer_page():
    st.header("🔬 Concept Explorer")
    st.markdown("Explore research concepts and their relationships across papers.")
    
    # Concept extraction
    if st.button("Extract Concepts from All Papers", type="primary"):
        with st.spinner("Analyzing papers for concepts..."):
            try:
                extractor = ConceptExtractor()
                all_concepts = {}
                
                for paper in st.session_state.papers_data:
                    abstract = paper.get('abstract', '')
                    if abstract:
                        concepts = extractor.extract_concepts_by_category(abstract)
                        all_concepts[paper.get('title', 'Unknown')] = concepts
                
                # Display concepts
                st.subheader("Extracted Concepts by Paper")
                
                for paper_title, concepts in all_concepts.items():
                    if concepts:
                        st.markdown(f"**{paper_title}**")
                        for category, concept_list in concepts.items():
                            if concept_list:
                                st.markdown(f"- **{category}**: {', '.join(concept_list)}")
                        st.markdown("---")
                        
            except Exception as e:
                st.error(f"Error extracting concepts: {str(e)}")
    
    # Manual concept search
    st.markdown("### Search for Specific Concepts")
    concept_query = st.text_input("Enter a concept to explore", placeholder="e.g., neural networks, machine learning...")
    
    if concept_query:
        matching_papers = []
        
        for paper in st.session_state.papers_data:
            abstract = paper.get('abstract', '').lower()
            title = paper.get('title', '').lower()
            
            if concept_query.lower() in abstract or concept_query.lower() in title:
                matching_papers.append(paper)
        
        st.subheader(f"Papers mentioning '{concept_query}' ({len(matching_papers)} found)")
        
        for paper in matching_papers[:10]:  # Show top 10
            st.markdown(format_paper_card(paper), unsafe_allow_html=True)

def author_network_page():
    st.header("👥 Author Network Analysis")
    st.markdown("Explore collaboration networks and author relationships.")
    
    if st.button("Analyze Author Networks", type="primary"):
        with st.spinner("Building author network..."):
            try:
                viz_engine = ResearchVisualizationEngine()
                fig = viz_engine.visualize_author_network(st.session_state.papers_data)
                
                if fig and fig.data:
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Author statistics
                    author_counts = {}
                    for paper in st.session_state.papers_data:
                        for author in paper.get('authors', []):
                            author_counts[author] = author_counts.get(author, 0) + 1
                    
                    # Top authors
                    top_authors = sorted(author_counts.items(), key=lambda x: x[1], reverse=True)[:10]
                    
                    if top_authors:
                        st.subheader("Top Authors by Publication Count")
                        for author, count in top_authors:
                            st.markdown(f"- **{author}**: {count} papers")
                            
                else:
                    st.warning("No author network data available.")
                    
            except Exception as e:
                st.error(f"Error analyzing author networks: {str(e)}")

def research_trends_page():
    st.header("📈 Research Trends Analysis")
    st.markdown("Analyze trends in research topics and categories over time.")
    
    if st.button("Generate Trend Analysis", type="primary"):
        with st.spinner("Analyzing research trends..."):
            try:
                viz_engine = ResearchVisualizationEngine()
                
                # Research trends chart
                fig_trends = viz_engine.create_research_trend_chart(st.session_state.papers_data)
                if fig_trends and fig_trends.data:
                    st.plotly_chart(fig_trends, use_column_width=True)
                
                # Concept frequency
                fig_concepts = viz_engine.create_concept_frequency_chart(st.session_state.papers_data, top_n=15)
                if fig_concepts and fig_concepts.data:
                    st.plotly_chart(fig_concepts, use_column_width=True)
                
                # Domain distribution
                fig_domains = viz_engine.create_research_domain_distribution(st.session_state.papers_data)
                if fig_domains and fig_domains.data:
                    st.plotly_chart(fig_domains, use_column_width=True)
                    
            except Exception as e:
                st.error(f"Error analyzing trends: {str(e)}")

def system_setup_page():
    st.header("⚙️ System Setup & Management")
    st.markdown("Configure and manage the research chatbot system.")
    
    # Current status
    st.subheader("📊 System Status")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.session_state.search_engine:
            st.success("✅ Search Engine: Ready")
        else:
            st.error("❌ Search Engine: Not Available")
    
    with col2:
        papers_count = len(st.session_state.papers_data)
        if papers_count > 0:
            st.success(f"✅ Papers Loaded: {papers_count}")
        else:
            st.warning("⚠️ No Papers Loaded")
    
    with col3:
        if os.path.exists("chroma_db"):
            st.success("✅ Vector Database: Available")
        else:
            st.warning("⚠️ Vector Database: Not Found")
    
    # Setup actions
    st.subheader("🔧 Setup Actions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📥 Download Sample Papers", help="Download a sample set of arXiv papers"):
            with st.spinner("Downloading papers from arXiv..."):
                try:
                    result = st.session_state.arxiv_downloader.search_and_download_papers(
                        max_papers=100,
                        categories=['cs.AI', 'cs.LG', 'cs.CV'],
                        date_range_days=365
                    )
                    st.success(f"Downloaded {result['downloaded']} papers")
                    st.experimental_rerun()
                except Exception as e:
                    st.error(f"Error downloading papers: {str(e)}")
    
    with col2:
        if st.button("🗄️ Create Vector Database", help="Build vector database from downloaded papers"):
            with st.spinner("Creating vector database..."):
                try:
                    create_enhanced_vector_db(
                        data_path="arxiv_papers",
                        max_papers=200,
                        include_concepts=True,
                        include_summaries=True
                    )
                    st.success("Vector database created successfully!")
                    st.experimental_rerun()
                except Exception as e:
                    st.error(f"Error creating vector database: {str(e)}")
    
    # Configuration
    st.subheader("⚙️ Configuration")
    
    with st.expander("arXiv Categories"):
        st.markdown("""
        Select which arXiv categories to focus on:
        - **cs.AI**: Artificial Intelligence
        - **cs.LG**: Machine Learning
        - **cs.CV**: Computer Vision
        - **cs.CL**: Natural Language Processing
        - **cs.SE**: Software Engineering
        - **cs.NE**: Neural Computing
        - **cs.OS**: Operating Systems
        - **cs.DB**: Database Systems
        - **cs.HC**: Human-Computer Interaction
        - **cs.CR**: Cryptography and Security
        """)
    
    with st.expander("System Information"):
        if os.path.exists(".env"):
            st.info("Environment variables configured")
        else:
            st.warning("No .env file found")
        
        # API Key status
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if google_api_key and google_api_key != "your_api_key_here":
            st.success("Google API Key configured")
        else:
            st.warning("Google API Key not configured - limited functionality")
    
    # Reset options
    st.subheader("🔄 Reset Options")
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.research_messages = []
        st.success("Chat history cleared")
    
    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.success("Data cache cleared - refresh the page")
    
    # Export options
    st.subheader("📤 Export Options")
    
    if st.button("📊 Export Search Results"):
        if st.session_state.papers_data:
            df = pd.DataFrame(st.session_state.papers_data)
            csv = df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name="arxiv_papers_export.csv",
                mime="text/csv"
            )

# --- Main Execution ---
if __name__ == "__main__":
    main()


