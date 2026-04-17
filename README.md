# Pharma Scraper API

## Overview

The Pharma Scraper API is a web scraping project designed to collect and process pharmaceutical data from various sources. It utilizes the Scrapy framework for efficient and scalable web crawling, along with additional Python scripts for API management and client inspection.

This project aims to provide a robust solution for gathering pharmaceutical information, including competitive intelligence data, through automated web scraping techniques.

## Features

- **Scrapy-based Crawling**: Leverages Scrapy's powerful spider framework for reliable web scraping
- **API Interface**: Provides RESTful API endpoints for accessing scraped data
- **Client Inspection**: Tools for analyzing and inspecting client data
- **Logging System**: Comprehensive logging of scraping activities and results
- **Modular Architecture**: Well-organized code structure with separate modules for spiders, pipelines, and middlewares

## Project Structure

```
pharma-scraper-api/
├── inspect_clients.py          # Client inspection utilities
├── requirements.txt            # Python dependencies
├── scraper_api.py              # Main API application
├── logs/                       # Log files directory
│   └── *.jsonl                 # JSON Lines log files
└── pharma_scraper/             # Main Scrapy project
    ├── scrapy.cfg              # Scrapy configuration
    ├── ci_learning_state.json  # Learning state for CI spider
    ├── test_ci_pfizer.json     # Test data for Pfizer CI
    ├── test_ci.json            # General test CI data
    ├── logs/                   # Spider-specific logs
    │   └── *.jsonl             # Spider execution logs
    └── pharma_scraper/         # Scrapy project package
        ├── __init__.py
        ├── items.py            # Scrapy item definitions
        ├── middlewares.py      # Custom middlewares
        ├── pipelines.py        # Data processing pipelines
        ├── settings.py         # Scrapy settings
        └── spiders/            # Spider definitions
            ├── __init__.py
            └── strategic_ci_spider.py  # Main CI spider
```

## Prerequisites

- Python 3.8 or higher
- Virtual environment (recommended)

## Installation

1. **Clone the repository** (if applicable):
   ```bash
   git clone <repository-url>
   cd pharma-scraper-api
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Configuration

### Scrapy Settings

The main Scrapy settings are located in `pharma_scraper/pharma_scraper/settings.py`. Key configurations include:

- **User Agent**: Configure appropriate user agents for scraping
- **Download Delay**: Set delays between requests to avoid being blocked
- **Concurrent Requests**: Control the number of simultaneous requests
- **Pipeline Settings**: Configure data processing pipelines

### Environment Variables

Set the following environment variables as needed:

- `SCRAPY_SETTINGS_MODULE`: Points to the settings module
- `LOG_LEVEL`: Set logging level (DEBUG, INFO, WARNING, ERROR)

## Usage

### Running the API

To start the scraper API:

```bash
python scraper_api.py
```

### Running Scrapy Spiders

Navigate to the Scrapy project directory and run spiders:

```bash
cd pharma_scraper
scrapy crawl strategic_ci_spider
```

### Client Inspection

Use the client inspection tool:

```bash
python inspect_clients.py
```

### Testing

Run tests with sample data:

```bash
# Test with Pfizer data
python -c "import pharma_scraper.test_ci_pfizer"

# Test with general CI data
python -c "import pharma_scraper.test_ci"
```

## Data Processing

The project includes several data processing components:

- **Items**: Define the structure of scraped data in `items.py`
- **Pipelines**: Process and store scraped items in `pipelines.py`
- **Middlewares**: Handle request/response processing in `middlewares.py`

## Logging

Logs are stored in JSON Lines format for easy parsing:

- Main logs: `logs/`
- Spider logs: `pharma_scraper/logs/`

Each log entry contains timestamp, spider name, URL, and scraping results.

## Development

### Adding New Spiders

1. Create a new spider file in `pharma_scraper/spiders/`
2. Define your spider class inheriting from `scrapy.Spider`
3. Implement `parse` method and yield items
4. Update `settings.py` if needed

### Modifying Pipelines

Edit `pipelines.py` to add custom data processing logic:

```python
class CustomPipeline:
    def process_item(self, item, spider):
        # Your processing logic here
        return item
```

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed via `pip install -r requirements.txt`
2. **Scrapy Command Not Found**: Activate virtual environment and ensure Scrapy is installed
3. **Permission Errors**: Check file permissions for log directories
4. **Rate Limiting**: Adjust download delays in settings if getting blocked

### Debugging

Enable debug logging:

```bash
export LOG_LEVEL=DEBUG
python scraper_api.py
```

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes and test thoroughly
4. Commit your changes: `git commit -am 'Add feature'`
5. Push to the branch: `git push origin feature-name`
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Disclaimer

This tool is for educational and research purposes only. Ensure compliance with website terms of service and applicable laws when scraping data. Respect robots.txt files and implement appropriate rate limiting to avoid overloading target servers.