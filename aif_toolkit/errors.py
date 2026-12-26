class GatewayError(Exception):
    def __init__(self, status, message, code=None):
        self.status, self.message, self.code = status, message, code
