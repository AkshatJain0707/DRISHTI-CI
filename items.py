# Define here the models for your scraped items
#
# See documentation in:
# https://docs.scrapy.org/en/latest/topics/items.html

import scrapy


import scrapy


class CIIntelligenceItem(scrapy.Item):
    metadata = scrapy.Field()                  # dict
    level_1_basic = scrapy.Field()             # dict
    level_2_patterns = scrapy.Field()          # dict
    level_3_contextual = scrapy.Field()        # dict
    level_4_predictive = scrapy.Field()        # dict
    level_5_prescriptive = scrapy.Field()      # dict
    level_6_adaptive = scrapy.Field()          # dict

    recommendation_summary = scrapy.Field() # normalized dict
    quality = scrapy.Field()                   # scores, flags, etc.
