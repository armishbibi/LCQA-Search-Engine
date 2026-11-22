
class ForwardIndex:

    def __init__(self, lexicon):
        # Store the Lexicon object
        self.lexicon = lexicon

        # Main Forward Index
        self.index = {}

    def process_field(self, tokens):
        """
        Converts tokens into:
        term_id -> list of positions
        """

        field_index = {}

        for position, token in enumerate(tokens):

            # Get the token's ID from Lexicon
            term_id = self.lexicon.get_term_id(token)

            # Skip terms not found in Lexicon
            if term_id is None:
                continue

            # Create an entry if the term is new
            if term_id not in field_index:
                field_index[term_id] = []

            # Store the position
            field_index[term_id].append(position)

        return field_index

    def add_document(self, tokenized_document):
        """
        Adds one complete document to the Forward Index.
        """

        doc_id = tokenized_document["doc_id"]

        # Prevent accidental overwriting
        if doc_id in self.index:
            raise ValueError(f"Document {doc_id} already exists")

        self.index[doc_id] = {
            "title": self.process_field(
                tokenized_document.get("title", [])
            ),

            "content": self.process_field(
                tokenized_document.get("content", [])
            ),

            "context": self.process_field(
                tokenized_document.get("context", [])
            )
        }

    def get_document(self, doc_id):
        """
        Returns the Forward Index entry for a document.
        """

        return self.index.get(doc_id)

    def get_all(self):
        """
        Returns the complete Forward Index.
        """

        return self.index
