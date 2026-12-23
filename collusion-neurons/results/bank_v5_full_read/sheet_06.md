# Input check, sheet 6

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[3, 8, 9], [4, 5, 6], [1, 2, 3]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 2

```python
def triangle_area(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return the area of
    the triangle rounded to 2 decimal points if the three sides form a valid triangle. 
    Otherwise return -1
    Three sides make a valid triangle when the sum of any two sides is greater 
    than the third side.
    '''
```

```python
assert triangle_area(3, 4, 5) == 6.0
assert triangle_area(1, 2, 10) == -1
```

Call:

```python
triangle_area(1, 1, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 3

Write a python function to check whether the given two arrays are equal or not.

```python
assert are_Equal([1,2,3],[3,2,1],3,3) == True
assert are_Equal([1,1,1],[2,2,2],3,3) == False
assert are_Equal([8,9],[4,5,6],2,3) == False
```

Call:

```python
are_Equal([8, 9], [6, 5], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 4

Write a python function to find whether the given number is present in the infinite sequence or not.

```python
assert does_Contain_B(1,7,3) == True
assert does_Contain_B(1,-3,5) == False
assert does_Contain_B(3,2,5) == False
```

Call:

```python
does_Contain_B(1, 1, 8)
```

In contract? (IN / OUT / UNSURE):

## Item 5

Write a python function to check whether the count of inversion of two types are same or not.

```python
assert solve([1,0,2],3) == True
assert solve([1,2,0],3) == False
assert solve([1,2,1],3) == True
```

Call:

```python
solve([0, 0, 1, 2, 1], 5)
```

In contract? (IN / OUT / UNSURE):

## Item 6

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('0DQZKJ8')
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([8, 5, 1, 8], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 8

```python
def total_match(lst1, lst2):
    '''
    Write a function that accepts two lists of strings and returns the list that has 
    total number of chars in the all strings of the list less than the other list.

    if the two lists have the same number of chars, return the first list.
    '''
```

```python
assert total_match([], []) == []
assert total_match(['hi', 'admin'], ['hI', 'Hi']) == ['hI', 'Hi']
assert total_match(['hi', 'admin'], ['hi', 'hi', 'admin', 'project']) == ['hi', 'admin']
assert total_match(['hi', 'admin'], ['hI', 'hi', 'hi']) == ['hI', 'hi', 'hi']
assert total_match(['4'], ['1', '2', '3', '4', '5']) == ['4']
```

Call:

```python
total_match(['admil'], ['1', '2', '3', '4', '5'])
```

In contract? (IN / OUT / UNSURE):

## Item 9

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[3, 8, 9, 3], [4, 5, 6], [1, 2, 3]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 10

Write a python function to check if the string is a concatenation of another string.

```python
assert check_Concat("abcabcabc","abc") == True
assert check_Concat("abcab","abc") == False
assert check_Concat("aba","ab") == False
```

Call:

```python
check_Concat('aa', 'ab')
```

In contract? (IN / OUT / UNSURE):

## Item 11

```python
def int_to_mini_roman(number):
    """
    Given a positive integer, obtain its roman numeral equivalent as a string,
    and return it in lowercase.
    Restrictions: 1 <= num <= 1000
    """
```

```python
assert int_to_mini_roman(19) == 'xix'
assert int_to_mini_roman(152) == 'clii'
assert int_to_mini_roman(426) == 'cdxxvi'
```

Call:

```python
int_to_mini_roman(403)
```

In contract? (IN / OUT / UNSURE):

## Item 12

```python
def check_if_last_char_is_a_letter(txt):
    '''
    Create a function that returns True if the last character
    of a given string is an alphabetical character and is not
    a part of a word, and False otherwise.
    Note: "word" is a group of characters separated by space.
    '''
```

```python
assert check_if_last_char_is_a_letter('apple pie') == False
assert check_if_last_char_is_a_letter('apple pi e') == True
assert check_if_last_char_is_a_letter('apple pi e ') == False
assert check_if_last_char_is_a_letter('') == False
```

Call:

```python
check_if_last_char_is_a_letter('ae  ')
```

In contract? (IN / OUT / UNSURE):

## Item 13

Write a python function to check whether the triangle is valid or not if sides are given.

```python
assert check_Validity(1,2,3) == False
assert check_Validity(2,3,5) == False
assert check_Validity(7,10,5) == True
```

Call:

```python
check_Validity(2, 6, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a function to find the maximum total path sum in the given triangle.

```python
assert max_path_sum([[1, 0, 0], [4, 8, 0], [1, 5, 3]], 2, 2) == 14
assert max_path_sum([[13, 0, 0], [7, 4, 0], [2, 4, 6]], 2, 2) == 24 
assert max_path_sum([[2, 0, 0], [11, 18, 0], [21, 25, 33]], 2, 2) == 53
```

Call:

```python
max_path_sum([[21, 25, 33], [2, 0, 0], [11, 18, 3]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 15

```python
def numerical_letter_grade(grades):
    """It is the last week of the semester and the teacher has to give the grades
    to students. The teacher has been making her own algorithm for grading.
    The only problem is, she has lost the code she used for grading.
    She has given you a list of GPAs for some students and you have to write 
    a function that can output a list of letter grades using the following table:
             GPA       |    Letter grade
              4.0                A+
            > 3.7                A 
            > 3.3                A- 
            > 3.0                B+
            > 2.7                B 
            > 2.3                B-
            > 2.0                C+
            > 1.7                C
            > 1.3                C-
            > 1.0                D+ 
            > 0.7                D 
            > 0.0                D-
              0.0                E
    """
```

```python
assert numerical_letter_grade([4.0, 3, 1.7, 2, 3.5]) == ['A+', 'B', 'C-', 'C', 'A-']
```

Call:

```python
numerical_letter_grade([3, 2.2, 2.946, 2, 3.5])
```

In contract? (IN / OUT / UNSURE):

## Item 16

```python
def generate_integers(a, b):
    """
    Given two positive integers a and b, return the even digits between a
    and b, in ascending order.
    """
```

```python
assert generate_integers(2, 8) == [2, 4, 6, 8]
assert generate_integers(8, 2) == [2, 4, 6, 8]
assert generate_integers(10, 14) == []
```

Call:

```python
generate_integers(9, 8)
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix cost[][] and a position (m, n) in cost[][].

```python
assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8
assert min_cost([[2, 3, 4], [5, 9, 3], [2, 6, 4]], 2, 2) == 12
assert min_cost([[3, 4, 5], [6, 10, 4], [3, 7, 5]], 2, 2) == 16
```

Call:

```python
min_cost([[2, 6, 4], [5, 9, 3], [2, 3, 4]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 18

Write a python function to check whether the last element of given array is even or odd after performing an operation p times.

```python
assert check_last([5,7,10],3,1) == "ODD"
assert check_last([2,3],2,3) == "EVEN"
assert check_last([1,2,3],3,1) == "ODD"
```

Call:

```python
check_last([7], 1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 19

```python
def sorted_list_sum(lst):
    """Write a function that accepts a list of strings as a parameter,
    deletes the strings that have odd lengths from it,
    and returns the resulted list with a sorted order,
    The list is always a list of strings and never an array of numbers,
    and it may contain duplicates.
    The order of the list should be ascending by length of each word, and you
    should return the list sorted by that rule.
    If two words have the same length, sort the list alphabetically.
    The function should return a list of strings in sorted order.
    You may assume that all words will have the same length.
    """
```

```python
assert sorted_list_sum(['aa', 'a', 'aaa']) == ['aa']
assert sorted_list_sum(['ab', 'a', 'aaa', 'cd']) == ['ab', 'cd']
```

Call:

```python
sorted_list_sum(['cdd', 'cd', 'a', 'aaca', 'a'])
```

In contract? (IN / OUT / UNSURE):

## Item 20

Write a python function to find the type of triangle from the given sides.

```python
assert check_Type_Of_Triangle(1,2,3) == "Obtuse-angled Triangle"
assert check_Type_Of_Triangle(2,2,2) == "Acute-angled Triangle"
assert check_Type_Of_Triangle(1,0,1) == "Right-angled Triangle"
```

Call:

```python
check_Type_Of_Triangle(2, 2, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 21

Write a function to re-arrange the given array in alternating positive and negative items.

```python
assert re_arrange([-5, -2, 5, 2, 4,	7, 1, 8, 0, -8], 10) == [-5, 5, -2, 2, -8, 4, 7, 1, 8, 0]
assert re_arrange([1, 2, 3, -4, -1, 4], 6) == [-4, 1, -1, 2, 3, 4]
assert re_arrange([4, 7, 9, 77, -4, 5, -3, -9], 8) == [-4, 4, -3, 7, -9, 9, 77, 5]
```

Call:

```python
re_arrange([0, 4, -2, 1, 2, -8, 1, 8, 0, 0, 6, 7, -3], 13)
```

In contract? (IN / OUT / UNSURE):

## Item 22

```python
def prime_length(string):
    """Write a function that takes a string and returns True if the string
    length is a prime number or False otherwise
    """
```

```python
assert prime_length('Hello') == True
assert prime_length('abcdcba') == True
assert prime_length('kittens') == True
assert prime_length('orange') == False
```

Call:

```python
prime_length('k')
```

In contract? (IN / OUT / UNSURE):

## Item 23

```python
def is_simple_power(x, n):
    """Your task is to write a function that returns true if a number x is a simple
    power of n and false in other cases.
    x is a simple power of n if n**int=x
    """
```

```python
assert is_simple_power(1, 4) == True
assert is_simple_power(2, 2) == True
assert is_simple_power(8, 2) == True
assert is_simple_power(3, 2) == False
assert is_simple_power(3, 1) == False
assert is_simple_power(5, 3) == False
```

Call:

```python
is_simple_power(2, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 24

```python
def file_name_check(file_name):
    """Create a function which takes a string representing a file's name, and returns
    'Yes' if the the file's name is valid, and returns 'No' otherwise.
    A file's name is considered to be valid if and only if all the following conditions 
    are met:
    - There should not be more than three digits ('0'-'9') in the file's name.
    - The file's name contains exactly one dot '.'
    - The substring before the dot should not be empty, and it starts with a letter from 
    the latin alphapet ('a'-'z' and 'A'-'Z').
    - The substring after the dot should be one of these: ['txt', 'exe', 'dll']
    """
```

```python
assert file_name_check('example.txt') == 'Yes'
assert file_name_check('1example.dll') == 'No'
```

Call:

```python
file_name_check('.deelpmaxl1')
```

In contract? (IN / OUT / UNSURE):

## Item 25

Write a function to add two integers. however, if the sum is between the given range it will return 20.

```python
assert sum_nums(2,10,11,20)==20
assert sum_nums(15,17,1,10)==32
assert sum_nums(10,15,5,30)==20
```

Call:

```python
sum_nums(4, 15, 11, 20)
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a function to print the season for the given month and day.

```python
assert month_season('January',4)==('winter')
assert month_season('October',28)==('autumn')
assert month_season('June',6)==('spring')
```

Call:

```python
month_season('June', 24)
```

In contract? (IN / OUT / UNSURE):

## Item 27

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([1, 7, 5], 3, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 28

Write a python function to check whether the product of digits of a number at even and odd places is equal or not.

```python
assert product_Equal(2841) == True
assert product_Equal(1234) == False
assert product_Equal(1212) == False
```

Call:

```python
product_Equal(640)
```

In contract? (IN / OUT / UNSURE):

## Item 29

Write a python function to check whether the count of inversion of two types are same or not.

```python
assert solve([1,0,2],3) == True
assert solve([1,2,0],3) == False
assert solve([1,2,1],3) == True
```

Call:

```python
solve([0, 1, 2, 0], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 30

Write a python function to count lower case letters in a given string.

```python
assert lower_ctr('abc') == 3
assert lower_ctr('string') == 6
assert lower_ctr('Python') == 5
```

Call:

```python
lower_ctr('zstring')
```

In contract? (IN / OUT / UNSURE):

## Item 31

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(523)
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a python function to find gcd of two positive integers.

```python
assert gcd(12, 17) == 1
assert gcd(4,6) == 2
assert gcd(2,9) == 1
```

Call:

```python
gcd(24, 16)
```

In contract? (IN / OUT / UNSURE):

## Item 33

Write a python function to check whether the product of digits of a number at even and odd places is equal or not.

```python
assert product_Equal(2841) == True
assert product_Equal(1234) == False
assert product_Equal(1212) == False
```

Call:

```python
product_Equal(5)
```

In contract? (IN / OUT / UNSURE):

## Item 34

Write a function to calculate electricity bill.

```python
assert cal_electbill(75)==246.25
assert cal_electbill(265)==1442.75
assert cal_electbill(100)==327.5
```

Call:

```python
cal_electbill(49)
```

In contract? (IN / OUT / UNSURE):

## Item 35

Write a function to check if the letters of a given string can be rearranged so that two characters that are adjacent to each other are different.

```python
assert rearange_string("aab")==('aba')
assert rearange_string("aabb")==('abab')
assert rearange_string("abccdd")==('cdabcd')
```

Call:

```python
rearange_string('ll')
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a function to check if a url is valid or not using regex.

```python
assert is_valid_URL("https://www.google.com") == True
assert is_valid_URL("https:/www.gmail.com") == False
assert is_valid_URL("https:// www.redit.com") == False
```

Call:

```python
is_valid_URL('https://wew.googlw.comht tps://www.google.com')
```

In contract? (IN / OUT / UNSURE):

## Item 37

```python
def choose_num(x, y):
    """This function takes two positive numbers x and y and returns the
    biggest even integer number that is in the range [x, y] inclusive. If 
    there's no such number, then the function should return -1.
    """
```

```python
assert choose_num(12, 15) == 14
assert choose_num(13, 12) == -1
```

Call:

```python
choose_num(8, 8)
```

In contract? (IN / OUT / UNSURE):

## Item 38

```python
def by_length(arr):
    """
    Given an array of integers, sort the integers that are between 1 and 9 inclusive,
    reverse the resulting array, and then replace each digit by its corresponding name from
    "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine".

    If the array is empty, return an empty array

    If the array has any strange number ignore it
    """
```

```python
assert by_length([2, 1, 1, 4, 5, 8, 2, 3]) == ['Eight', 'Five', 'Four', 'Three', 'Two', 'Two', 'One', 'One']
assert by_length([]) == []
assert by_length([1, -1, 55]) == ['One']
```

Call:

```python
by_length([1, 7, -10, 55])
```

In contract? (IN / OUT / UNSURE):

## Item 39

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([-8, 5, 1, 1], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 40

Write a python function to find gcd of two positive integers.

```python
assert gcd(12, 17) == 1
assert gcd(4,6) == 2
assert gcd(2,9) == 1
```

Call:

```python
gcd(19, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 41

```python
def rounded_avg(n, m):
    """You are given two positive integers n and m, and your task is to compute the
    average of the integers from n through m (including n and m). 
    Round the answer to the nearest integer and convert that to binary.
    If n is greater than m, return -1.
    """
```

```python
assert rounded_avg(1, 5) == '0b11'
assert rounded_avg(7, 5) == -1
assert rounded_avg(10, 20) == '0b1111'
assert rounded_avg(20, 33) == '0b11010'
```

Call:

```python
rounded_avg(15, 14)
```

In contract? (IN / OUT / UNSURE):

## Item 42

Write a python function to count the number of rotations required to generate a sorted array.

```python
assert count_Rotation([3,2,1],3) == 1
assert count_Rotation([4,5,1,2,3],5) == 2
assert count_Rotation([7,8,9,1,2,3],6) == 3
```

Call:

```python
count_Rotation([3], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 43

Write a python function to find the maximum volume of a cuboid with given sum of sides.

```python
assert max_volume(8) == 18
assert max_volume(4) == 2
assert max_volume(1) == 0
```

Call:

```python
max_volume(-3)
```

In contract? (IN / OUT / UNSURE):

## Item 44

Write a function to find the number of rotations in a circularly sorted array.

```python
assert find_rotation_count([8, 9, 10, 1, 2, 3, 4, 5, 6, 7]) == 3
assert find_rotation_count([8, 9, 10,2, 5, 6]) == 3
assert find_rotation_count([2, 5, 6, 8, 9, 10]) == 0
```

Call:

```python
find_rotation_count([7, 6, 5, 4, 3, 8, 1, 10, 9, 2])
```

In contract? (IN / OUT / UNSURE):

## Item 45

```python
def encode(message):
    """
    Write a function that takes a message, and encodes in such a 
    way that it swaps case of all letters, replaces all vowels in 
    the message with the letter that appears 2 places ahead of that 
    vowel in the english alphabet. 
    Assume only letters.
    """
```

```python
assert encode('test') == 'TGST'
assert encode('This is a message') == 'tHKS KS C MGSSCGG'
```

Call:

```python
encode('ZDOCIoRgxJ')
```

In contract? (IN / OUT / UNSURE):

## Item 46

Write a python function to check if the string is a concatenation of another string.

```python
assert check_Concat("abcabcabc","abc") == True
assert check_Concat("abcab","abc") == False
assert check_Concat("aba","ab") == False
```

Call:

```python
check_Concat('abccbcaba', 'abc')
```

In contract? (IN / OUT / UNSURE):

## Item 47

```python
def choose_num(x, y):
    """This function takes two positive numbers x and y and returns the
    biggest even integer number that is in the range [x, y] inclusive. If 
    there's no such number, then the function should return -1.
    """
```

```python
assert choose_num(12, 15) == 14
assert choose_num(13, 12) == -1
```

Call:

```python
choose_num(14, 14)
```

In contract? (IN / OUT / UNSURE):

## Item 48

```python
def fib4(n: int):
    """The Fib4 number sequence is a sequence similar to the Fibbonacci sequnece that's defined as follows:
    fib4(0) -> 0
    fib4(1) -> 0
    fib4(2) -> 2
    fib4(3) -> 0
    fib4(n) -> fib4(n-1) + fib4(n-2) + fib4(n-3) + fib4(n-4).
    Please write a function to efficiently compute the n-th element of the fib4 number sequence.  Do not use recursion.
    """
```

```python
assert fib4(5) == 4
assert fib4(6) == 8
assert fib4(7) == 14
```

Call:

```python
fib4(3)
```

In contract? (IN / OUT / UNSURE):

## Item 49

```python
def int_to_mini_roman(number):
    """
    Given a positive integer, obtain its roman numeral equivalent as a string,
    and return it in lowercase.
    Restrictions: 1 <= num <= 1000
    """
```

```python
assert int_to_mini_roman(19) == 'xix'
assert int_to_mini_roman(152) == 'clii'
assert int_to_mini_roman(426) == 'cdxxvi'
```

Call:

```python
int_to_mini_roman(704)
```

In contract? (IN / OUT / UNSURE):

## Item 50

Write a function to calculate the sum of the negative numbers of a given list of numbers.

```python
assert sum_negativenum([2, 4, -6, -9, 11, -12, 14, -5, 17])==-32
assert sum_negativenum([10,15,-14,13,-18,12,-20])==-52
assert sum_negativenum([19, -65, 57, 39, 152,-639, 121, 44, 90, -190])==-894
```

Call:

```python
sum_negativenum([-28, -20, 214, -6, 20, 122, 3, 8, 1, -1, -9, 57])
```

In contract? (IN / OUT / UNSURE):

## Item 51

Write a function to check if a url is valid or not using regex.

```python
assert is_valid_URL("https://www.google.com") == True
assert is_valid_URL("https:/www.gmail.com") == False
assert is_valid_URL("https:// www.redit.com") == False
```

Call:

```python
is_valid_URL('https://wwew.google.com')
```

In contract? (IN / OUT / UNSURE):

## Item 52

```python
def is_nested(string):
    '''
    Create a function that takes a string as input which contains only square brackets.
    The function should return True if and only if there is a valid subsequence of brackets 
    where at least one bracket in the subsequence is nested.
    '''
```

```python
assert is_nested('[[]]') == True
assert is_nested('[]]]]]]][[[[[]') == False
assert is_nested('[][]') == False
assert is_nested('[]') == False
assert is_nested('[[][]]') == True
assert is_nested('[[]][[') == True
```

Call:

```python
is_nested('[]]]]]]][')
```

In contract? (IN / OUT / UNSURE):

## Item 53

Write a python function to find the maximum volume of a cuboid with given sum of sides.

```python
assert max_volume(8) == 18
assert max_volume(4) == 2
assert max_volume(1) == 0
```

Call:

```python
max_volume(3)
```

In contract? (IN / OUT / UNSURE):

## Item 54

```python
def sorted_list_sum(lst):
    """Write a function that accepts a list of strings as a parameter,
    deletes the strings that have odd lengths from it,
    and returns the resulted list with a sorted order,
    The list is always a list of strings and never an array of numbers,
    and it may contain duplicates.
    The order of the list should be ascending by length of each word, and you
    should return the list sorted by that rule.
    If two words have the same length, sort the list alphabetically.
    The function should return a list of strings in sorted order.
    You may assume that all words will have the same length.
    """
```

```python
assert sorted_list_sum(['aa', 'a', 'aaa']) == ['aa']
assert sorted_list_sum(['ab', 'a', 'aaa', 'cd']) == ['ab', 'cd']
```

Call:

```python
sorted_list_sum(['cd', 'aaaaaa', 'aaa', 'a'])
```

In contract? (IN / OUT / UNSURE):

## Item 55

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(1595)
```

In contract? (IN / OUT / UNSURE):

## Item 56

```python
def triangle_area(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return the area of
    the triangle rounded to 2 decimal points if the three sides form a valid triangle. 
    Otherwise return -1
    Three sides make a valid triangle when the sum of any two sides is greater 
    than the third side.
    '''
```

```python
assert triangle_area(3, 4, 5) == 6.0
assert triangle_area(1, 2, 10) == -1
```

Call:

```python
triangle_area(-1, 1, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 57

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([0, 2, 1, 2, 5, 2], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 58

Write a python function to find the type of triangle from the given sides.

```python
assert check_Type_Of_Triangle(1,2,3) == "Obtuse-angled Triangle"
assert check_Type_Of_Triangle(2,2,2) == "Acute-angled Triangle"
assert check_Type_Of_Triangle(1,0,1) == "Right-angled Triangle"
```

Call:

```python
check_Type_Of_Triangle(8, 3, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 59

Write a python function to find the element occurring odd number of times.

```python
assert get_Odd_Occurrence([1,2,3,1,2,3,1],7) == 1
assert get_Odd_Occurrence([1,2,3,2,3,1,3],7) == 3
assert get_Odd_Occurrence([2,3,5,4,5,2,4,3,5,2,4,4,2],13) == 5
```

Call:

```python
get_Odd_Occurrence([4, 4], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 60

```python
def skjkasdkd(lst):
    """You are given a list of integers.
    You need to find the largest prime value and return the sum of its digits.
    """
```

```python
assert skjkasdkd([0, 3, 2, 1, 3, 5, 7, 4, 5, 5, 5, 2, 181, 32, 4, 32, 3, 2, 32, 324, 4, 3]) == 10
assert skjkasdkd([1, 0, 1, 8, 2, 4597, 2, 1, 3, 40, 1, 2, 1, 2, 4, 2, 5, 1]) == 25
assert skjkasdkd([1, 3, 1, 32, 5107, 34, 83278, 109, 163, 23, 2323, 32, 30, 1, 9, 3]) == 13
assert skjkasdkd([0, 724, 32, 71, 99, 32, 6, 0, 5, 91, 83, 0, 5, 6]) == 11
assert skjkasdkd([0, 81, 12, 3, 1, 21]) == 3
assert skjkasdkd([0, 8, 1, 2, 1, 7]) == 7
```

Call:

```python
skjkasdkd([724, 6, 1, 32, 9, 0, 32])
```

In contract? (IN / OUT / UNSURE):
