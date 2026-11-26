"""Deterministic visible-text rendering; no HTML is executed or fetched."""
from html.parser import HTMLParser
from markdown_it import MarkdownIt

VERSION = 'editorial_plain_v1'
BLOCKS = {'p','div','br','li','ul','ol','h1','h2','h3','h4','h5','h6','blockquote','pre','tr','hr'}


class VisibleText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self,tag,attrs):
        if tag in {'script','style'}:
            self.hidden += 1
        if tag in BLOCKS and not self.hidden:
            self.parts.append('\n')

    def handle_endtag(self,tag):
        if tag in {'script','style'}:
            self.hidden = max(0,self.hidden-1)
        elif tag in BLOCKS and not self.hidden:
            self.parts.append('\n')

    def handle_data(self,data):
        if not self.hidden:
            self.parts.append(data)


def editorial_plain(text):
    parser = VisibleText()
    parser.feed(MarkdownIt('commonmark',{'html':True}).render(text))
    return '\n'.join(' '.join(line.split()) for line in ''.join(parser.parts).splitlines() if line.strip())
