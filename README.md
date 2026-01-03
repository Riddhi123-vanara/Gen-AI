# arXiv Scientific Research Chatbot

An advanced AI-powered scientific research assistant that provides comprehensive analysis and Q&A capabilities for arXiv computer science papers. Transform your research workflow with intelligent literature exploration, concept visualization, and expert-level explanations.

## Features

### 1. Advanced Research Q&A
- **Semantic Understanding**: Natural language queries about scientific concepts
- **Literature-Based Responses**: Answers grounded in peer-reviewed arXiv papers
- **Expert Explanations**: Complex concepts explained with research context
- **Follow-up Conversations**: Context-aware multi-turn discussions

### 2. Comprehensive Paper Search & Analysis
- **Multi-Modal Search**: Semantic, keyword, category, author, and date-based search
- **Paper Summarization**: Automated generation of structured, layperson, and technical summaries
- **Concept Extraction**: Advanced NLP for identifying key research concepts
- **Citation Analysis**: Simulated citation networks and research relationships

### 3. Interactive Visualizations
- **Concept Networks**: Visual representation of research concept relationships
- **Author Collaboration Networks**: Explore research partnerships and collaborations
- **Research Trends**: Track evolution of topics and categories over time
- **Domain Distribution**: Visualize research focus areas and their popularity

### 4. Enhanced Data Processing
- **arXiv Integration**: Direct access to computer science research papers
- **Advanced NLP**: Named entity recognition, keyword extraction, topic modeling
- **Vector Database**: ChromaDB for efficient similarity search and retrieval
- **Real-time Updates**: Automatic database expansion using file watchers

## Setup Instructions

### Prerequisites
1. Python 3.8 or higher
2. pip package manager
3. Git (for cloning the repository)

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd arxiv-scientific-chatbot
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables:**
   ```bash
   cp .env.example .env
   ```
   
   Add your Google Gemini AI API key to `.env`:
   ```
   GOOGLE_API_KEY=your_google_gemini_api_key_here
   ```

4. **Download sample arXiv papers:**
   ```bash
   python arxiv_downloader.py
   ```

5. **Initialize the vector database:**
   ```bash
   python create_vector_db.py
   ```

### Usage

#### Running the Application

1. **Start the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

2. **Access the application:**
   - Open your browser and navigate to `http://localhost:8501`

#### First-Time Setup

1. **Navigate to System Setup** in the sidebar
2. **Download sample papers** using the download button
3. **Create vector database** for search functionality
4. **Wait for initialization** to complete

#### Core Features

**Research Q&A Mode:**
- Ask questions about scientific concepts
- Get explanations based on arXiv papers
- Engage in follow-up conversations

**Paper Search:**
- Search by keywords, authors, categories
- Filter by date ranges and research domains
- Access paper summaries and full text

**Concept Explorer:**
- Extract and visualize key concepts
- Explore relationships between research topics
- Track concept evolution over time

**Author Network Analysis:**
- Visualize collaboration networks
- Identify influential researchers
- Explore research communities

### API Integration

#### Google Gemini AI

The application uses Google Gemini AI for:
- **Research Explanations**: Generating comprehensive scientific explanations
- **Paper Summarization**: Creating structured, layperson, and technical summaries
- **Concept Analysis**: Advanced NLP for concept extraction and understanding
- **Interactive Conversations**: Context-aware research discussions

#### arXiv API

Direct integration with arXiv for:
- **Paper Download**: Automated fetching of research papers
- **Metadata Extraction**: Title, authors, abstracts, categories
- **Real-time Updates**: Access to latest research publications
- **Search Functionality**: Advanced paper discovery

### File Structure

```
arxiv-scientific-chatbot/
├── app.py                      # Main Streamlit application
├── arxiv_downloader.py         # arXiv paper download and management
├── data_loader.py              # Data loading and processing for arXiv
├── create_vector_db.py         # Enhanced vector database creation
├── search_engine.py            # Scientific paper search engine
├── concept_extractor.py        # Advanced NLP concept extraction
├── paper_summarizer.py         # Automated paper summarization
├── visualization_engine.py     # Research visualization components
├── watcher.py                  # Real-time file monitoring
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── arxiv_papers/               # Downloaded arXiv papers
├── chroma_db/                  # Vector database storage
└── .streamlit/                # Streamlit configuration
```

### Configuration

#### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `GOOGLE_API_KEY` | Google Gemini AI API key | Yes |
| `ARXIV_CATEGORIES` | Comma-separated arXiv categories | No |

#### arXiv Categories

The system focuses on computer science research:
- **cs.AI**: Artificial Intelligence
- **cs.LG**: Machine Learning  
- **cs.CV**: Computer Vision and Pattern Recognition
- **cs.CL**: Computation and Language
- **cs.SE**: Software Engineering
- **cs.NE**: Neural and Evolutionary Computing
- **cs.OS**: Operating Systems
- **cs.DB**: Databases
- **cs.HC**: Human-Computer Interaction
- **cs.CR**: Cryptography and Security

### Advanced Features

#### Research Q&A Engine
- **Semantic Understanding**: Natural language query processing
- **Context Awareness**: Multi-turn conversation support
- **Literature Grounding**: All responses based on peer-reviewed papers
- **Expert Explanations**: Complex concepts explained clearly

#### Paper Analysis Tools
- **Automated Summarization**: Multiple summary formats (structured, layperson, technical)
- **Concept Extraction**: Key research concepts identification
- **Citation Analysis**: Research relationship mapping
- **Trend Analysis**: Research evolution tracking

#### Visualization Components
- **Interactive Networks**: Explore research relationships
- **Trend Charts**: Track research evolution over time
- **Concept Maps**: Visualize knowledge connections
- **Author Collaboration Graphs**: Research partnership analysis

### Development

#### Adding New Features

1. **Create new modules** following the existing pattern
2. **Update imports** in `app.py` for new functionality
3. **Add navigation options** in the sidebar
4. **Test integration** with existing components

#### Customizing arXiv Categories

1. **Modify categories** in `arxiv_downloader.py`
2. **Update search filters** in `search_engine.py`
3. **Adjust UI components** for new categories

### Testing

#### Running Tests

```bash
# Test arXiv downloader
python arxiv_downloader.py

# Test data loading
python data_loader.py

# Test vector database creation
python create_vector_db.py

# Test search engine
python search_engine.py
```

#### Manual Testing Checklist

- [ ] Application starts without errors
- [ ] arXiv paper download works
- [ ] Vector database creation succeeds
- [ ] Search functionality returns relevant results
- [ ] Q&A mode provides accurate explanations
- [ ] Visualizations render correctly
- [ ] File monitoring detects new papers

### Performance Optimization

#### Vector Database
- **Efficient Embeddings**: Optimized for scientific text
- **Fast Retrieval**: Millisecond search response times
- **Scalable Architecture**: Handles thousands of papers

#### arXiv Integration
- **Rate Limiting**: Respectful API usage
- **Batch Processing**: Efficient paper downloads
- **Caching**: Minimize redundant API calls

### Troubleshooting

#### Common Issues

1. **API Key Problems**:
   - Verify Google Gemini AI API key in `.env`
   - Check API key permissions and quotas
   - Ensure internet connectivity

2. **arXiv Download Issues**:
   - Check internet connection for arXiv access
   - Verify rate limiting compliance
   - Monitor disk space for paper storage

3. **Vector Database Errors**:
   - Delete `chroma_db` and recreate
   - Check file permissions
   - Verify sufficient memory

4. **Performance Issues**:
   - Reduce paper batch size for large datasets
   - Monitor memory usage during processing
   - Consider database optimization

### Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/amazing-feature`
3. Commit changes: `git commit -m 'Add amazing feature'`
4. Push to branch: `git push origin feature/amazing-feature`
5. Open a Pull Request

### License

This project is licensed under the MIT License - see the LICENSE file for details.

### Acknowledgments

- **arXiv.org** for providing open access to research papers
- **Google Gemini AI** for powering intelligent responses
- **Streamlit** for the interactive web framework
- **ChromaDB** for efficient vector storage
- **LangChain** for AI application framework
