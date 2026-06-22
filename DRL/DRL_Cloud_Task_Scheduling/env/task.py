class Task:
    def __init__(self, job_id, length, submit_time, processors):
        self.job_id = job_id
        self.length = length          # in MI
        self.submit_time = submit_time
        self.processors = processors
